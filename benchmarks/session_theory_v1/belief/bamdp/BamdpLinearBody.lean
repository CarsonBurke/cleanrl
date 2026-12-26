import BamdpOnePrice

/-!
# A body with moves of its own, and coverage read off the belief

The body goes `x' = A x + B u + chance` and is paid `x'·v - x'ᵀQx'/2 - uᵀRu/2` for the place it comes to. `A`, `B`, `Q`, `R` and the spread of the chance are known, `v` is hidden; one unbroken life, no discount, the pay seen as `± Y` with that mean. Against `BamdpOnePrice` this adds moves of its own, and beliefs to start from that anything may have told.

**In short.** The equation over acts left and coverage holds for this body, with a floor for any agent and an agent, where `A`, `B`, `Q`, `R` and the kicks share their axes and are alike in the two directions of each circle (`Law`). The coverage in it may be what any belief knows. For matrices that don't share axes there is only the loss as a sum of squares, no floor and no agent.

**Any known moves** (`Moves`, matrices).
* `lacks_any`: any agent's loss beside who is told is exactly `Σ (u - best)ᵀ M n (u - best) / 2`, `M n = R + Bᵀ S n B` by the backward recursion. The chance may be any that has mean 0 and a known spread `W`. `W` costs who is told the same, so it isn't in the loss. There are no lots in it; `lacks` has them, for the body below.
* `best` is linear in place and `v`. `certainty`: what living by the mean `g` loses is `(g - v)ᵀ C n (g - v) / 2`. The place is gone from it.
* `goes`, `undone`: what chance brings lives on through the loop closed, `left n = A - B M⁻¹ Bᵀ S A`, **not through `A`**. Where acts cost nothing and reach everywhere, nothing is left of it an act on.

**The body whose directions keep apart** (`Law`; circle `i` has `a`, `q > 0`, `ρ = r / b² ≥ 0`, `|a| ≤ 1`, 1 too, and a kick `δ ≥ 0`). The act is written as where it means to come to, `y = a x + b u` (`steer`).

    U 0 P = 0,   U (n + 1) P = cares n · Y² / P + min over 0 ≤ b ≤ s of (toil n · b + U n (P + b + δ²))

`toil n = (q + stay n + ρ) / 2`, `cares n = (lead n)² / (2 (q + stay n + ρ))`, by the backward recursion. Two numbers of the body are in the bounds: `t = q + ρ`, and **`k`, for how long a move is felt**, `t / (t - ρ |a|) ≤ 1 + ρ / q`.
* `floor`: **from any beliefs any agent loses at least `Σ U (acts left) (2 m Y² + T) / times K`**, in the mean over them, Bayes too. `T` is what the beliefs know (`Knows`), whatever told them. The factor hangs on `K ≥ k` alone: `times k = 22 k / 3 + 17 k³ / 2`.
* `later`, `later_even`: `J` acts into the life of any agent, what it has yet to lose is no less than the equation at what its places so far have told, `Σ x xᵀ` across the circle: of its strays, its kicks and its mean alike. So an agent that asks by turns without lots is charged for what it knows, which `OnePrice` didn't do.
* `near_later`: from beliefs whose record has coverage `P` and a mean no farther out than `5 / 2 · Y² / P` squared, the agent `near` loses at most `5 / 2 · Σ U (acts left) P`.
* `both`: so **from beliefs that know no more than `c` times the record they hand over, the best to be had is one equation over acts left and coverage, both ways**, within `5 / 2 · c · times K`, which is about `21 c K³` for large `K`. `ratio`: from the start, in every world, with `c = 1`.
* `one_objective`: `near` does best by `worth`, the pay as if the mean were true less what will be lost. Coverage is by direction there (`pair`), so a stray in one direction is priced by itself, and to stray alike in both comes out of it (`pair_ge`). Only the reach `s` is still given: what an act has room for.
* `quiet`, `quiet_start`: certainty alone comes out, the stray exactly 0, for every length of life where `δ² > k² / (2 m t²)`, and in lives shorter than `(2 m t Y / k)²`.
* `U_size`: `U ≍ (Y² / P + (Y² / (t δ)²) log (1 + N δ² / Q)) / t`, and `≍ (Y² / P + N Y² / (t² Q)) / t` for `δ = 0`. Asking stops at `Q = min (Y √N / t) (Y² / (t δ)²)`, or at `P` if that is more. The constants are 1 / (8 k²) and 11 k² / 2. Kicked: a log. Dead: `√N`.

**What was expected, and what isn't so.**
1. The loss as squares with known weights: so, for all matrices.
2. `A`, `B`, `W` decide what chance shows: not by themselves. `Q` and `R` are in it, since the body undoes what chance did as far as that is cheap. With the axes shared the place's own spread is the kick's, but for powers of `k`.
3. One rule for kicked and dead directions: so, for each circle. **With axes not shared the place belongs in the equation too** (by hand): with `|v|` known on a circle and `q` not alike in its two directions, the best place isn't along `v`, so going there tells which way `v` points. Certainty then learns in a dead body as well, and `√N` there is due to the body being round. What certainty shows for nothing would have to be counted by the agent's own mean, which isn't known beforehand.
4. Strays through `A` change constants only, by powers of `k` (`across`: what is left of an old place is `1 - 1 / k` of it at most). So the place needn't be in the equation here, only bounded, by what `Y` must be (`box_le`).

**Boundedness.** A box `|x| ≤ L` for the means, kicks `± δ`, and `Y` at least twice what any act there can pay (`fits`). It costs a large `Y`: it grows as `k⁴` or so with what is carried over, and early losses with it. A normal chance would do without the box; the floor would then need Gaussian integrals in place of `har_step`, and wasn't tried.

**Held against what would make it empty.** The prior is the same for all `N`. With the guess held at 0 one loses `~ N / 2` for `a ≥ 0`. `q = 1`, `s = 1 / (m t²)`, kicks `κ / (t √m)`, the least box `Room` allows and the least `Y` for it, `d = 2 m` (job 47917; 200 and 48 lives, one error of the mean). "never": no strays at all, over `U`.

      d    N     a     ρ     k     κ    Y      strays   floor   proved   drawn              guess 0   never
      2    10⁴   1     0     1     0    13.7   928      78      3080     2280 ± 80          5000      2.03
      2    10⁴   1     0     1     1    26.5   0        46      1840     1450 ± 70          5000      1
      2    10⁴   1     1/4   1.25  0    26.6   1046     86      5600     4290 ± 150         5000      1.13
      2    10⁴   0.9   1     1.82  all  68 +   0        38      5900 +   4800 to 4950       4950      1
      10   10⁴   ≥ 0   all   all   all         0        -       5500 +   4400 to 5000       5000      1
      2    10⁶   1     0     1     0    13.7   13200    870     34300    25500 ± 1900       500000    18.2
      2    10⁶   1     0     1     0.3  17.1   2340     440     17200    12500 ± 1000       500000    1.19
      2    10⁶   1     0     1     1    26.5   0        146     5800     4300 ± 300         500000    1
      2    10⁶   1     1/4   1.25  0    26.6   31800    1250    80000    62000 ± 6000       500000    7.79
      2    10⁶   1     1/4   1.25  1    51.4   0        390     24800    18600 ± 1300       500000    1
      2    10⁶   0.9   1     1.82  0    67.8   123000   1580    254000   172000 ± 11000     495000    2.44
      2    10⁶   0.9   1     1.82  1    121    0        1010    163000   128000 ± 9000      495000    1
      2    10⁶   -0.9  1     1.82  0    67.8   41600    600     97000    79000 ± 8000       108000    1.40
      10   10⁶   1     0     1     0    13.7   57200    4200    166000   125000 ± 4000      500000    3.78
      10   10⁶   1     0     1     1    26.5   0        1870    74000    53000 ± 2000       500000    1
      10   10⁶   1     1/4   1.25  0    26.6   107000   5500    352000   282000 ± 11000     500000    1.77
      10   10⁶   0.9   1     1.82  0    67.8   0        3800    619000   495000             495000    1

  At `N = 10⁴` it says little beyond the first two rows. At `10⁶` the proved loss is under guess 0 but for `d = 10` with `k = 1.82`. Drawn over floor is about 30 at `k = 1`, 50 at 1.25 and 110 to 130 at 1.82, so the factor's growth in `k` is there in the numbers; whether floor or agent is to blame isn't known.

What it does not say.
* **`both` asks for a record that fits the belief.** `near` in its own life counts only its lots and kicks. Its places tell more, its mean's among them, so later in its life `c` isn't bounded by anything here, and nothing says that its rest is near best from its own beliefs then. An agent with a full filter is in `BamdpFullBelief`.
* **`both` is for beliefs with one peak.** Coverage doesn't see a second one: with `|v|` known on a circle, places along one direction tell `v` but for its mirror image, and the record can be well covered while certainty is wrong half the time (`peaks_cost` in `review/untilwrong/UntilWrongLinear.lean`).
* `later` counts a place by what lies across a turn of `v`. `later_even` counts the whole place, which is more than it tells: places along `v` say little of where `v` lies across. Where nothing is kicked that makes it too low by about `√N` (`along`, `later_bends`, same file).
* `T` is one number a circle. It is information in the sense of `har`, in the mean over the records; beliefs that differ much in what they know are only held to their mean.
* Losses are beside `tells`, which who is told reaches only where the box has room for the best act (`Room` has it). In a tighter box `floor` still holds but beside more than can be had.
* The two directions of a circle must be alike, `|v|` is known on each circle and only its direction hidden, and `s ≥ 1 / (m t²)`.
* `|a| > 1` isn't treated, nor `q = 0`.
* How far `near` strays is fixed before the life starts, as in `OnePrice`. It is told `N`, `D`, `δ`, `Y`, `m` and `|v|`.

Sources. `lacks_any` is the square completed in the Riccati recursion, textbook (Åström; Bertsekas), here with a cost that is linear in the hidden part. `two`, `act_owes`, `near_circle` follow `BamdpOnePrice`; new are the moves, the beliefs, `later`, `both` and `pair`. From memory, not looked up: with known moves and costs that are unknown, regret is `√N` when only the paid cost is seen (Cassel, Koren 2020, "Bandit linear control") and polylog when whole cost functions are seen and curved (Agarwal, Hazan, Singh 2019); with unknown moves certainty with fading noise has `√N` (Simchowitz, Foster 2020). I know of none that has log and `√N` in one rule by what chance reaches, nor an equation over coverage with a floor for it, and I didn't search.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace LinearBody
open Ladder LossyMemory Account HeldPlan NearBest NearBestMoves OnePrice

/-! ### The equation once more: weights that needn't grow, and two directions apart -/

section Owe
variable {q w : ℕ → ℝ} {f : ℕ → ℝ} {r s : ℝ} (hq : ∀ n, 0 ≤ q n) (hw : ∀ n, 0 ≤ w n) (hr : 0 ≤ r) (hD : ∀ n, 0 ≤ f n)

include hq hw hr hD in
/-- `OnePrice.owe_buy` for weights that only have a bound. -/
theorem buy_any (hs : 0 < s) {V p Q₀ : ℝ} (hV : ∀ n, w n ≤ V) (hp : ∀ n, q n ≤ p) (hQ : 0 < Q₀) : ∀ n {P b : ℝ}, Q₀ ≤ P → 0 ≤ b →
    owe q w r f s n P ≤ (p + V * (r / Q₀) / s) * b + V * (r / Q₀) + run w r f n (P + b)
  | 0, P, b, hP, hb => by
    have h0 : 0 ≤ V := (hw 0).trans (hV 0)
    have h2 : 0 ≤ p := (hq 0).trans (hp 0)
    simp only [owe, run]; positivity
  | n + 1, P, b, hP, hb => by
    have hP0 := hQ.trans_le hP
    have hf := hD n
    have h0 : 0 ≤ V := (hw 0).trans (hV 0)
    have h1 : w n * (r / P) ≤ V * (r / Q₀) := mul_le_mul (hV n) (div_le_div_of_nonneg_left hr hQ hP) (by positivity) h0
    have h5 : 0 ≤ w n * (r / (P + b)) := mul_nonneg (hw n) (by positivity)
    rw [run]
    rcases le_total b s with h | h
    · have h3 := owe_le (s := s) hq hw hr hD n hP0 hb h
      have h4 := owe_run (s := s) hq hw hr hD hs.le n (P := P + b + f n) (by linarith)
      have h6 := mul_le_mul_of_nonneg_right (hp n) hb
      have h7 : 0 ≤ V * (r / Q₀) / s * b := by positivity
      linarith
    · have h3 := owe_le (s := s) hq hw hr hD n hP0 hs.le le_rfl
      have h4 := buy_any hs hV hp hQ n (P := P + s + f n) (b := b - s) (by linarith) (sub_nonneg.2 h)
      rw [show P + s + f n + (b - s) = P + b + f n by ring] at h4
      have h6 := mul_le_mul_of_nonneg_right (hp n) hs.le
      have h8 : V * (r / Q₀) / s * s = V * (r / Q₀) := div_mul_cancel₀ _ hs.ne'
      linarith

include hq hw hr hD in
/-- `OnePrice.least` for such weights. -/
theorem least_any (hs : 0 < s) {V p : ℝ} (hV : ∀ n, w n ≤ V) (hp : ∀ n, q n ≤ p) {N : ℕ} {P a κ B : ℝ} (hP : 0 < P) (ha : 0 ≤ a) (hκ : 0 < κ) (hB : 0 ≤ B) (h : κ * run w r f N (P + a * B) ≤ B) :
    owe q w r f s N P ≤ ((p + V * (r / P) / s) * a + 1 / κ) * B + V * (r / P) := by
  have h1 := buy_any hq hw hr hD hs hV hp hP N le_rfl (mul_nonneg ha hB)
  have h2 : run w r f N (P + a * B) ≤ 1 / κ * B := by rw [one_div, inv_mul_eq_div, le_div_iff₀ hκ]; linarith
  linarith

include hq hw hr hD in
/-- Larger weights, more to lose. -/
lemma owe_weigh {w' : ℕ → ℝ} (hs : 0 ≤ s) (h : ∀ n, w n ≤ w' n) : ∀ n {P : ℝ}, 0 < P → owe q w r f s n P ≤ owe q w' r f s n P
  | 0, _, _ => le_rfl
  | n + 1, P, hP => by
    obtain ⟨b, ⟨h1, h2⟩, -, h3⟩ := owe_met (s := s) hq (fun n => (hw n).trans (h n)) hr hD hs n hP
    have h4 := owe_le (s := s) hq hw hr hD n hP h1 h2
    have h5 := owe_weigh hs h n (P := P + b + f n) (by linarith [hD n])
    have h6 := mul_le_mul_of_nonneg_right (h n) (by positivity : 0 ≤ r / P)
    rw [h3]; linarith

include hq hw hr hD in
/-- Covered `c` times as well, no less than a `c`th is left to lose. -/
lemma owe_wide (hs : 0 ≤ s) {c : ℝ} (hc : 1 ≤ c) : ∀ n {P : ℝ}, 0 < P → owe q w r f s n P ≤ c * owe q w r f s n (c * P)
  | 0, _, _ => by simp [owe]
  | n + 1, P, hP => by
    have hc0 : 0 < c := by linarith
    obtain ⟨b, ⟨h1, h2⟩, -, h3⟩ := owe_met (s := s) hq hw hr hD hs n (mul_pos hc0 hP)
    have h4 := owe_le (s := s) hq hw hr hD n hP h1 h2
    have hP' : 0 < P + b + f n := by linarith [hD n]
    have h5 := owe_wide hs hc n hP'
    have h6 := owe_anti (s := s) hq hw hr hD hs n (P := c * P + b + f n) (P' := c * (P + b + f n)) (by linarith [hD n, mul_pos hc0 hP]) (by nlinarith [hD n])
    have h7 := mul_le_mul_of_nonneg_left h6 hc0.le
    have h8 := mul_nonneg (sub_nonneg.2 hc) (mul_nonneg (hq n) h1)
    have e : c * (w n * (r / (c * P))) = w n * (r / P) := by field_simp
    rw [h3, mul_add, e]; linarith

/-- One scale is free. -/
lemma owe_scale {t : ℝ} (ht : 0 < t) : ∀ n (P : ℝ), owe q w r f s n P = 1 / t * owe (fun n => q n / t) (fun n => t * w n) (t ^ 2 * r) (fun n => t ^ 2 * f n) (t ^ 2 * s) n (t ^ 2 * P)
  | 0, _ => by simp [owe]
  | n + 1, P => by
    rw [owe, owe, mul_add]
    congr 1
    · by_cases hP : P = 0
      · simp [hP]
      · field_simp
    · rw [Real.mul_iInf_of_nonneg (by positivity)]
      refine Equiv.iInf_congr ⟨fun b => ⟨t ^ 2 * b.1, mul_nonneg (sq_nonneg t) b.2.1, mul_le_mul_of_nonneg_left b.2.2 (sq_nonneg t)⟩, fun b => ⟨b.1 / t ^ 2, div_nonneg b.2.1 (sq_nonneg t), (div_le_iff₀' (by positivity)).2 b.2.2⟩, fun b => Subtype.ext (by simp only; field_simp), fun b => Subtype.ext (by simp only; field_simp)⟩ fun b => ?_
      simp only [Equiv.coe_fn_mk]
      rw [owe_scale ht n (P + b.1 + f n), mul_add]
      congr 1
      · field_simp
      · congr 2; ring

/-- **The equation for two directions that needn't be covered alike**: a stray along one of them is priced by itself. What one act may stray is held for both together. -/
noncomputable def pair (q w : ℕ → ℝ) (r : ℝ) (f : ℕ → ℝ) (s : ℝ) : ℕ → ℝ → ℝ → ℝ
  | 0, _, _ => 0
  | n + 1, P, P' => w n * (r / P + r / P') + ⨅ b : {b : ℝ × ℝ // (0 ≤ b.1 ∧ 0 ≤ b.2) ∧ b.1 + b.2 ≤ 2 * s}, (q n * (b.1.1 + b.1.2) + pair q w r f s n (P + b.1.1 + f n) (P' + b.1.2 + f n))

include hq hw hr hD in
lemma pair_nonneg : ∀ n {P P' : ℝ}, 0 < P → 0 < P' → 0 ≤ pair q w r f s n P P'
  | 0, _, _, _, _ => le_rfl
  | n + 1, P, P', hP, hP' => add_nonneg (mul_nonneg (hw n) (by positivity)) (Real.iInf_nonneg fun b => add_nonneg (mul_nonneg (hq n) (add_nonneg b.2.1.1 b.2.1.2)) (pair_nonneg n (by linarith [hD n, b.2.1.1]) (by linarith [hD n, b.2.1.2])))

include hq hw hr hD in
/-- To cover both alike is never worse. -/
lemma pair_ge (hs : 0 ≤ s) : ∀ n {P P' : ℝ}, 0 < P → 0 < P' → 2 * owe q w r f s n ((P + P') / 2) ≤ pair q w r f s n P P'
  | 0, _, _, _, _ => by simp [owe, pair]
  | n + 1, P, P', hP, hP' => by
    have : Nonempty {b : ℝ × ℝ // (0 ≤ b.1 ∧ 0 ≤ b.2) ∧ b.1 + b.2 ≤ 2 * s} := ⟨⟨(0, 0), ⟨le_rfl, le_rfl⟩, by simpa using hs⟩⟩
    have h1 : 2 * (r / ((P + P') / 2)) ≤ r / P + r / P' := by
      have e : r / P + r / P' - 2 * (r / ((P + P') / 2)) = r * (P - P') ^ 2 / (P * P' * (P + P')) := by field_simp; ring
      have : 0 ≤ r * (P - P') ^ 2 / (P * P' * (P + P')) := by positivity
      linarith
    have h2 := mul_le_mul_of_nonneg_left h1 (hw n)
    have h3 : 2 * owe q w r f s (n + 1) ((P + P') / 2) - w n * (2 * (r / ((P + P') / 2))) ≤ ⨅ b : {b : ℝ × ℝ // (0 ≤ b.1 ∧ 0 ≤ b.2) ∧ b.1 + b.2 ≤ 2 * s}, (q n * (b.1.1 + b.1.2) + pair q w r f s n (P + b.1.1 + f n) (P' + b.1.2 + f n)) := le_ciInf fun b => by
      obtain ⟨⟨b1, b2⟩, ⟨h1, h2⟩, h3⟩ := b
      simp only at h1 h2 h3 ⊢
      have h4 := owe_le (s := s) hq hw hr hD n (P := (P + P') / 2) (b := (b1 + b2) / 2) (by linarith) (by linarith) (by linarith)
      have h5 := pair_ge hs n (P := P + b1 + f n) (P' := P' + b2 + f n) (by linarith [hD n]) (by linarith [hD n])
      rw [show (P + b1 + f n + (P' + b2 + f n)) / 2 = (P + P') / 2 + (b1 + b2) / 2 + f n by ring] at h5
      linarith
    rw [pair]; linarith

include hq hw hr hD in
/-- And from where both are covered alike it is the equation. -/
lemma pair_le (hs : 0 ≤ s) : ∀ n {P : ℝ}, 0 < P → pair q w r f s n P P ≤ 2 * owe q w r f s n P
  | 0, _, _ => by simp [owe, pair]
  | n + 1, P, hP => by
    obtain ⟨b, ⟨h1, h2⟩, -, h3⟩ := owe_met (s := s) hq hw hr hD hs n hP
    have h4 := pair_le hs n (P := P + b + f n) (by linarith [hD n])
    have h5 := ciInf_le (f := fun b : {b : ℝ × ℝ // (0 ≤ b.1 ∧ 0 ≤ b.2) ∧ b.1 + b.2 ≤ 2 * s} => q n * (b.1.1 + b.1.2) + pair q w r f s n (P + b.1.1 + f n) (P + b.1.2 + f n))
      ⟨0, by rintro _ ⟨b, rfl⟩; exact add_nonneg (mul_nonneg (hq n) (add_nonneg b.2.1.1 b.2.1.2)) (pair_nonneg hq hw hr hD n (by linarith [hD n, b.2.1.1]) (by linarith [hD n, b.2.1.2]))⟩ ⟨(b, b), ⟨h1, h1⟩, by simp only; linarith⟩
    simp only at h5
    rw [pair, h3]; linarith
end Owe

/-! ### The body -/

/-- **A body with moves of its own, that turn together with what it is paid for**: on circle `i` the place goes `x' = a x + b u + chance`, and it pays `x' v - q x'² / 2 - r u² / 2`. With `y = a x + b u`, where it means to come to, the act costs `ρ (y - a x)² / 2`, `ρ = r / b²` (`steer`). -/
structure Law (m : ℕ) where
  a : Fin m → ℝ
  q : Fin m → ℝ
  ρ : Fin m → ℝ
  calm : ∀ i, |a i| ≤ 1
  hq : ∀ i, 0 < q i
  hρ : ∀ i, 0 ≤ ρ i

lemma steer {a b r x u : ℝ} (hb : b ≠ 0) : r * u ^ 2 / 2 = r / b ^ 2 / 2 * (a * x + b * u - a * x) ^ 2 := by field_simp; ring

namespace Law
variable {m : ℕ} (D : Law m) (i : Fin m)

/-- Backward, with `n` acts to go: what the square of the place costs yet (Riccati), -/
noncomputable def stay : ℕ → ℝ
  | 0 => 0
  | n + 1 => D.ρ i * D.a i ^ 2 * (D.q i + stay n) / (D.q i + stay n + D.ρ i)

/-- what a place along `v` pays, now and yet, -/
noncomputable def lead : ℕ → ℝ
  | 0 => 1
  | n + 1 => 1 + D.ρ i * D.a i / (D.q i + D.stay i n + D.ρ i) * lead n

/-- what `v` pays by itself, -/
noncomputable def won : ℕ → ℝ
  | 0 => 0
  | n + 1 => won n + D.lead i n ^ 2 / (D.q i + D.stay i n + D.ρ i)

/-- and what the kicks cost. -/
noncomputable def shake : ℕ → ℝ
  | 0 => 0
  | n + 1 => shake n + (D.q i + D.stay i n) / 2

/-- What a stray costs, for a square of 1. -/
noncomputable def toil (n : ℕ) : ℝ := (D.q i + D.stay i n + D.ρ i) / 2

/-- What a wrong mean costs, for a square of 1. -/
noncomputable def cares (n : ℕ) : ℝ := D.lead i n ^ 2 / (2 * (D.q i + D.stay i n + D.ρ i))

/-- `q + ρ`. -/
noncomputable def t : ℝ := D.q i + D.ρ i

/-- **For how long a move is felt**: at most `1 + ρ / q` acts, and `1` if nothing is carried over. -/
noncomputable def k : ℝ := D.t i / (D.t i - D.ρ i * |D.a i|)

lemma t_pos : 0 < D.t i := add_pos_of_pos_of_nonneg (D.hq i) (D.hρ i)
lemma left : D.q i ≤ D.t i - D.ρ i * |D.a i| := by unfold t; nlinarith [D.hρ i, D.calm i]
lemma k_ge : 1 ≤ D.k i := by
  have h1 := D.left i; have h2 := D.hq i
  rw [k, le_div_iff₀ (by linarith)]; nlinarith [mul_nonneg (D.hρ i) (abs_nonneg (D.a i))]
lemma k_le : D.k i ≤ 1 + D.ρ i / D.q i := by
  have h1 := D.left i; have h2 := D.hq i; have h3 := D.t_pos i
  calc _ ≤ D.t i / D.q i := div_le_div_of_nonneg_left h3.le h2 h1
    _ = _ := by unfold t; field_simp
/-- What is carried over in an act. -/
lemma carry : D.ρ i * |D.a i| / D.t i = 1 - 1 / D.k i := by
  have h1 := D.left i; have h2 := D.hq i; have h3 := D.t_pos i
  have : D.t i - D.ρ i * |D.a i| ≠ 0 := by linarith
  rw [k]; field_simp; ring

lemma stay_ok : ∀ n, 0 ≤ D.stay i n ∧ D.stay i n ≤ D.ρ i
  | 0 => ⟨le_rfl, D.hρ i⟩
  | n + 1 => by
    have h1 := (stay_ok n).1; have h2 := D.hq i; have h3 := D.hρ i
    have h4 : D.a i ^ 2 ≤ 1 := by rw [← sq_abs]; exact pow_le_one₀ (abs_nonneg _) (D.calm i)
    refine ⟨by unfold stay; positivity, ?_⟩
    have h5 : 0 < D.q i + D.stay i n + D.ρ i := by positivity
    unfold stay; rw [div_le_iff₀ h5]
    have h6 := mul_le_mul_of_nonneg_left h4 h3
    nlinarith [mul_le_mul_of_nonneg_right h6 (by positivity : 0 ≤ D.q i + D.stay i n), mul_nonneg h3 h3]

lemma toil_ge (n) : D.t i / 2 ≤ D.toil i n := by unfold toil t; linarith [(D.stay_ok i n).1]
lemma toil_le (n) : D.toil i n ≤ D.t i := by unfold toil t; linarith [(D.stay_ok i n).2, D.hq i]
lemma toil_nonneg (n) : 0 ≤ D.toil i n := by linarith [D.toil_ge i n, D.t_pos i]
lemma den_pos (n) : 0 < D.q i + D.stay i n + D.ρ i := by linarith [(D.stay_ok i n).1, D.hq i, D.hρ i]
lemma cares_nonneg (n) : 0 ≤ D.cares i n := by have := D.den_pos i n; unfold cares; positivity

lemma carried (n) : |D.ρ i * D.a i / (D.q i + D.stay i n + D.ρ i)| ≤ 1 - 1 / D.k i := by
  rw [← carry, abs_div, abs_mul, abs_of_nonneg (D.hρ i), abs_of_pos (D.den_pos i n)]
  exact div_le_div_of_nonneg_left (mul_nonneg (D.hρ i) (abs_nonneg _)) (D.t_pos i) (by unfold t; linarith [(D.stay_ok i n).1])

lemma lead_up (h : 0 ≤ D.a i) : ∀ n, 1 ≤ D.lead i n ∧ D.lead i n ≤ D.k i
  | 0 => ⟨le_rfl, D.k_ge i⟩
  | n + 1 => by
    obtain ⟨h1, h2⟩ := lead_up h n
    have h3 := (abs_le.1 (D.carried i n)).2
    have h4 : 0 ≤ D.ρ i * D.a i / (D.q i + D.stay i n + D.ρ i) := div_nonneg (mul_nonneg (D.hρ i) h) (D.den_pos i n).le
    have hk := D.k_ge i
    have h5 := mul_le_mul h3 h2 (by linarith) (h4.trans h3)
    have e : (1 - 1 / D.k i) * D.k i = D.k i - 1 := by have : D.k i ≠ 0 := by linarith
                                                       field_simp
    unfold lead; constructor <;> nlinarith
lemma lead_down (h : D.a i ≤ 0) : ∀ n, 1 / D.k i ≤ D.lead i n ∧ D.lead i n ≤ 1
  | 0 => ⟨(div_le_one (by linarith [D.k_ge i])).2 (D.k_ge i), le_rfl⟩
  | n + 1 => by
    obtain ⟨h1, h2⟩ := lead_down h n
    have h3 := (abs_le.1 (D.carried i n)).1
    have h4 : D.ρ i * D.a i / (D.q i + D.stay i n + D.ρ i) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (D.hρ i) h) (D.den_pos i n).le
    have h0 : 0 ≤ D.lead i n := le_trans (by have := D.k_ge i; positivity) h1
    unfold lead; constructor <;> nlinarith

/-- What a wrong mean costs hardly hangs on how many acts are left. -/
lemma cares_ok : ∃ V, (∀ n, D.cares i n ≤ V) ∧ V ≤ D.k i ^ 2 / (2 * D.t i) ∧ ∀ n, V ≤ 2 * D.k i ^ 2 * D.cares i n := by
  have hk := D.k_ge i; have ht := D.t_pos i
  have key : ∀ lo hi : ℝ, 0 < lo → hi ≤ D.k i → hi ^ 2 ≤ D.k i ^ 2 * lo ^ 2 → 0 ≤ hi → (∀ n, lo ≤ D.lead i n ∧ D.lead i n ≤ hi) → ∃ V, (∀ n, D.cares i n ≤ V) ∧ V ≤ D.k i ^ 2 / (2 * D.t i) ∧ ∀ n, V ≤ 2 * D.k i ^ 2 * D.cares i n := fun lo hi h0 h1 h2 h3 h => by
    refine ⟨hi ^ 2 / (2 * D.t i), fun n => ?_, div_le_div_of_nonneg_right (pow_le_pow_left₀ h3 h1 2) (by positivity), fun n => ?_⟩
    · exact div_le_div₀ (sq_nonneg _) (pow_le_pow_left₀ (h0.le.trans (h n).1) (h n).2 2) (by positivity) (by have := D.toil_ge i n; unfold toil at this; linarith)
    · have h4 := D.toil_le i n; have h5 := D.den_pos i n; unfold toil at h4
      have h6 := pow_le_pow_left₀ h0.le (h n).1 2
      calc _ ≤ D.k i ^ 2 * D.lead i n ^ 2 / (2 * D.t i) := div_le_div_of_nonneg_right (h2.trans (mul_le_mul_of_nonneg_left h6 (sq_nonneg _))) (by positivity)
        _ = 2 * D.k i ^ 2 * (D.lead i n ^ 2 / (2 * (2 * D.t i))) := by field_simp
        _ ≤ _ := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (by linarith)) (by positivity)
  rcases le_total 0 (D.a i) with h | h
  · exact key 1 (D.k i) one_pos le_rfl (by simp) (by linarith) (D.lead_up i h)
  · exact key (1 / D.k i) 1 (by positivity) hk (by rw [← mul_pow, mul_one_div_cancel (by linarith)]) zero_le_one (D.lead_down i h)

/-- **Where it is best to come to**, for who takes `v` for true: linear in the place and in `v`. -/
noncomputable def best (n : ℕ) (x v : Fin m × Bool → ℝ) : Fin m × Bool → ℝ := fun j => (D.lead j.1 n * v j + D.ρ j.1 * D.a j.1 * x j) / (D.q j.1 + D.stay j.1 n + D.ρ j.1)

/-- The mean pay of an act that comes down at `z`. -/
noncomputable def pays (v x y z : Fin m × Bool → ℝ) : ℝ := ∑ j, (z j * v j - D.q j.1 / 2 * z j ^ 2 - D.ρ j.1 / 2 * (y j - D.a j.1 * x j) ^ 2)

/-- What who is told `v` earns from `x`. -/
noncomputable def tells (δ : Fin m → ℝ) (v : Fin m × Bool → ℝ) (n : ℕ) (x : Fin m × Bool → ℝ) : ℝ := ∑ j, (D.won j.1 n / 2 * v j ^ 2 + (D.lead j.1 n - 1) * (x j * v j) - D.stay j.1 n / 2 * x j ^ 2 - D.shake j.1 n * δ j.1 ^ 2)

lemma pays_lands (δ : Fin m → ℝ) (v x y : Fin m × Bool → ℝ) (ε) : D.pays v x y (lands δ y ε) = (∑ j, (y j * v j - D.q j.1 / 2 * (y j ^ 2 + δ j.1 ^ 2) - D.ρ j.1 / 2 * (y j - D.a j.1 * x j) ^ 2)) + ∑ j, δ j.1 * (v j - D.q j.1 * y j) * sgn (ε j) := by
  rw [pays, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  have := sgn_sq (ε j); simp only [lands]; linear_combination (-D.q j.1 * δ j.1 ^ 2 / 2) * this

lemma tells_lands (δ : Fin m → ℝ) (v y : Fin m × Bool → ℝ) (n ε) : D.tells δ v n (lands δ y ε) = (∑ j, (D.won j.1 n / 2 * v j ^ 2 + (D.lead j.1 n - 1) * (y j * v j) - D.stay j.1 n / 2 * (y j ^ 2 + δ j.1 ^ 2) - D.shake j.1 n * δ j.1 ^ 2)) + ∑ j, δ j.1 * ((D.lead j.1 n - 1) * v j - D.stay j.1 n * y j) * sgn (ε j) := by
  rw [tells, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  have := sgn_sq (ε j); simp only [lands]; linear_combination (-D.stay j.1 n / 2 * δ j.1 ^ 2) * this

lemma lack (δ : Fin m → ℝ) (v x y : Fin m × Bool → ℝ) (n) : toss (fun ε => D.pays v x y (lands δ y ε) + D.tells δ v n (lands δ y ε)) = D.tells δ v (n + 1) x - ∑ j, D.toil j.1 n * (y j - D.best n x v j) ^ 2 := by
  rw [toss_add]; simp only [pays_lands, tells_lands, toss_line]
  rw [tells, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  have h2 := (D.den_pos j.1 n).ne'
  simp only [best, toil]; rw [stay, lead, won, shake]; field_simp; ring
end Law

section Body
variable {m : ℕ} {W H : Type*} [Fintype W] [Nonempty W] {L Y : ℝ} {D : Law m} {δ : Fin m → ℝ} {v : Fin m × Bool → ℝ}

/-- **A life.** An act may draw lots: it says for each `w` where to go. `W` of one thing is no lots. The lot, the kick and the pay are seen. -/
noncomputable def life (hY : 0 < Y) (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |D.pays v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2) (b : H → Box (Fin m × Bool) L) (nx : H → (W → Act m L δ) → W × (Fin m × Bool → Bool) × Bool → H) :
    Life H (W → Act m L δ) (W × (Fin m × Bool → Bool) × Bool) where
  p h a o := 1 / (Fintype.card W : ℝ) * ((1 / 2 : ℝ) ^ Fintype.card (Fin m × Bool) * ((1 + sgn o.2.2 * (D.pays v (b h).1 (a o.1).1 (lands δ (a o.1).1 o.2.1) / Y)) / 2))
  next := nx
  pay _ _ o := sgn o.2.2 * Y
  nn h a o := by
    have h1 : |D.pays v (b h).1 (a o.1).1 (lands δ (a o.1).1 o.2.1) / Y| ≤ 1 := by rw [abs_div, abs_of_pos hY, div_le_one hY]; linarith [hr (b h) (a o.1) o.2.1]
    have h2 := abs_le.1 h1
    refine mul_nonneg (by positivity) (mul_nonneg (by positivity) ?_)
    unfold sgn; split_ifs <;> linarith
  one h a := by
    rw [Fintype.sum_prod_type]
    refine Eq.trans (sum_congr rfl fun w _ => ?_) (lot_const (W := W) 1)
    rw [← mul_sum, Fintype.sum_prod_type]; congr 1
    refine Eq.trans (sum_congr rfl fun ε _ => ?_) (toss_const (k := Fin m × Bool) 1)
    rw [Fintype.sum_bool]; simp only [sgn, ite_true, Bool.false_eq_true, ite_false]; ring

variable (hY : 0 < Y) (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |D.pays v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2) {b : H → Box (Fin m × Bool) L} {nx : H → (W → Act m L δ) → W × (Fin m × Bool → Bool) × Bool → H}

lemma life_mean (h a) (F : W × (Fin m × Bool → Bool) × Bool → ℝ) : ∑ o, (life hY hr b nx).p h a o * F o =
    lot fun w => toss fun ε => (1 + D.pays v (b h).1 (a w).1 (lands δ (a w).1 ε) / Y) / 2 * F (w, ε, true) + (1 - D.pays v (b h).1 (a w).1 (lands δ (a w).1 ε) / Y) / 2 * F (w, ε, false) := by
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun w _ => ?_
  simp only [toss, mul_sum]; rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun ε _ => ?_
  rw [Fintype.sum_bool]; simp only [life, sgn, ite_true, Bool.false_eq_true, ite_false]; ring

variable (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1)
include hb

/-- **The loss is a sum of squares**: what an act strays from the best act for who is told, weighed by what is known beforehand. -/
theorem lacks (σ : ℕ → H → W → Act m L δ) : ∀ n h, D.tells δ v n (b h).1 - earn (life hY hr b nx) σ n h =
    toll (life hY hr b nx) σ (fun n h => lot fun w => ∑ j, D.toil j.1 n * ((σ n h w).1 j - D.best n (b h).1 v j) ^ 2) n h
  | 0, h => by simp [Law.tells, earn, toll, Law.won, Law.lead, Law.stay, Law.shake]
  | n + 1, h => by
    have h2 := life_mean hY hr (b := b) (nx := nx) h (σ n h) fun o => sgn o.2.2 * Y + D.tells δ v n (lands δ (σ n h o.1).1 o.2.1)
    have h3 : ∑ o, (life hY hr b nx).p h (σ n h) o * toll (life hY hr b nx) σ (fun n h => lot fun w => ∑ j, D.toil j.1 n * ((σ n h w).1 j - D.best n (b h).1 v j) ^ 2) n (nx h (σ n h) o) =
        ∑ o, (life hY hr b nx).p h (σ n h) o * (D.tells δ v n (lands δ (σ n h o.1).1 o.2.1) - earn (life hY hr b nx) σ n (nx h (σ n h) o)) := sum_congr rfl fun o _ => by rw [← lacks σ n, hb]
    rw [toll, earn]
    change _ = _ + ∑ o, (life hY hr b nx).p h (σ n h) o * toll (life hY hr b nx) σ _ n (nx h (σ n h) o)
    rw [h3]
    change _ - ∑ o, (life hY hr b nx).p h (σ n h) o * (sgn o.2.2 * Y + earn (life hY hr b nx) σ n (nx h (σ n h) o)) = _
    have h4 : (fun w : W => toss fun ε => (1 + D.pays v (b h).1 (σ n h w).1 (lands δ (σ n h w).1 ε) / Y) / 2 * (sgn true * Y + D.tells δ v n (lands δ (σ n h w).1 ε)) + (1 - D.pays v (b h).1 (σ n h w).1 (lands δ (σ n h w).1 ε) / Y) / 2 * (sgn false * Y + D.tells δ v n (lands δ (σ n h w).1 ε))) =
        fun w => D.tells δ v (n + 1) (b h).1 + -1 * (∑ j, D.toil j.1 n * ((σ n h w).1 j - D.best n (b h).1 v j) ^ 2) := by
      funext w
      rw [show D.tells δ v (n + 1) (b h).1 + -1 * (∑ j, D.toil j.1 n * ((σ n h w).1 j - D.best n (b h).1 v j) ^ 2) = D.tells δ v (n + 1) (b h).1 - ∑ j, D.toil j.1 n * ((σ n h w).1 j - D.best n (b h).1 v j) ^ 2 by ring, ← D.lack]
      congr 1; funext ε; simp only [sgn, ite_true, Bool.false_eq_true, ite_false]; field_simp; ring
    rw [h4, lot_add, lot_mul (-1), lot_const] at h2
    simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib] at h2 ⊢
    linarith
omit hb

/-- What an act lacks on circle `i`. -/
noncomputable def lackOn (D : Law m) (b : H → Box (Fin m × Bool) L) (σ : ℕ → H → W → Act m L δ) (i : Fin m) (v : Fin m × Bool → ℝ) (n : ℕ) (h : H) : ℝ := lot fun w => D.toil i n * ∑ s, ((σ n h w).1 (i, s) - D.best n (b h).1 v (i, s)) ^ 2

include hb in
/-- Circle by circle. -/
theorem lacks_on (σ : ℕ → H → W → Act m L δ) (n h) : D.tells δ v n (b h).1 - earn (life hY hr b nx) σ n h = ∑ i, toll (life hY hr b nx) σ (lackOn D b σ i v) n h := by
  rw [lacks hY hr hb, ← toll_sum]; congr 1
  funext n h; simp only [lackOn, Fintype.sum_prod_type, mul_sum, lot_sum]
end Body

/-! ### One objective -/

section Near
variable {m : ℕ} {L Y : ℝ} {D : Law m} {s δ : Fin m → ℝ} {v : Fin m × Bool → ℝ}

/-- **What a circle is worth knowing**: the equation with the weights of this body, `σ² = Y²`, kicks `δ²`, strays up to `s` squared. -/
noncomputable def U (D : Law m) (s δ : Fin m → ℝ) (Y : ℝ) (i : Fin m) : ℕ → ℝ → ℝ := owe (D.toil i) (D.cares i) (Y ^ 2) (fun _ => δ i ^ 2) (s i)

open Classical in
/-- The best stray by it, squared. -/
noncomputable def pick (D : Law m) (s δ : Fin m → ℝ) (Y : ℝ) (i : Fin m) (n : ℕ) (P : ℝ) : ℝ :=
  if h : ∃ b, (0 ≤ b ∧ b ≤ s i) ∧ ∀ b', 0 ≤ b' → b' ≤ s i → D.toil i n * b + U D s δ Y i n (P + b + δ i ^ 2) ≤ D.toil i n * b' + U D s δ Y i n (P + b' + δ i ^ 2) then h.choose else 0

lemma pick_in (hs : ∀ i, 0 ≤ s i) (i n P) : 0 ≤ pick D s δ Y i n P ∧ pick D s δ Y i n P ≤ s i := by
  unfold pick; split_ifs with h
  · exact h.choose_spec.1
  · exact ⟨le_rfl, hs i⟩

lemma pick_best (hs : ∀ i, 0 ≤ s i) (i n) {P : ℝ} (hP : 0 < P) :
    (∀ b', 0 ≤ b' → b' ≤ s i → D.toil i n * pick D s δ Y i n P + U D s δ Y i n (P + pick D s δ Y i n P + δ i ^ 2) ≤ D.toil i n * b' + U D s δ Y i n (P + b' + δ i ^ 2)) ∧
    U D s δ Y i (n + 1) P = D.cares i n * (Y ^ 2 / P) + (D.toil i n * pick D s δ Y i n P + U D s δ Y i n (P + pick D s δ Y i n P + δ i ^ 2)) := by
  obtain ⟨b, hb, h1, h2⟩ := owe_met (q := D.toil i) (w := D.cares i) (r := Y ^ 2) (f := fun _ => δ i ^ 2) (s := s i) (D.toil_nonneg i) (D.cares_nonneg i) (sq_nonneg _) (fun _ => sq_nonneg _) (hs i) n hP
  have h : ∃ b, (0 ≤ b ∧ b ≤ s i) ∧ ∀ b', 0 ≤ b' → b' ≤ s i → D.toil i n * b + U D s δ Y i n (P + b + δ i ^ 2) ≤ D.toil i n * b' + U D s δ Y i n (P + b' + δ i ^ 2) := ⟨b, hb, h1⟩
  have e : pick D s δ Y i n P = h.choose := by unfold pick; exact dite_eq_left h
  have h3 := h.choose_spec
  rw [← e] at h3
  refine ⟨h3.2, ?_⟩
  change owe _ _ _ _ _ _ _ = _
  rw [h2]; congr 1
  exact le_antisymm (h1 _ h3.1.1 h3.1.2) (h3.2 _ hb.1 hb.2)

/-- Room for what is best by any mean, the kick and the stray. -/
def Room (D : Law m) (L : ℝ) (s δ : Fin m → ℝ) : Prop := ∀ i, (0 ≤ δ i ∧ 0 ≤ s i) ∧ D.k i / D.t i / √m + √(s i) + δ i ≤ L / D.k i

lemma best_in (hR : Room D L s δ) (n) (x : Box (Fin m × Bool) L) {u : Fin m × Bool → ℝ} (hu : ∀ j, |u j| ≤ 1 / √m) (j) : |D.best n x.1 u j| ≤ L - √(s j.1) - δ j.1 := by
  have ht := D.t_pos j.1; have hk := D.k_ge j.1; have hT := D.den_pos j.1 n; have h0 := (D.stay_ok j.1 n).1; have hρ := D.hρ j.1
  have hL : 0 ≤ L := (abs_nonneg _).trans (x.2 j)
  have hl : |D.lead j.1 n| ≤ D.k j.1 := by
    rcases le_total 0 (D.a j.1) with h | h
    · have := D.lead_up j.1 h n; exact abs_le.2 ⟨by linarith, this.2⟩
    · have := D.lead_down j.1 h n; have h1 : 0 ≤ 1 / D.k j.1 := by positivity
      exact abs_le.2 ⟨by linarith, by linarith⟩
  rw [Law.best, abs_div, abs_of_pos hT, div_le_iff₀ hT]
  have h1 : |D.lead j.1 n * u j + D.ρ j.1 * D.a j.1 * x.1 j| ≤ D.k j.1 * (1 / √m) + D.ρ j.1 * |D.a j.1| * L := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg hρ]
    exact add_le_add (mul_le_mul hl (hu j) (abs_nonneg _) (by linarith)) (mul_le_mul_of_nonneg_left (x.2 j) (by positivity))
  have h2 : D.ρ j.1 * |D.a j.1| = (1 - 1 / D.k j.1) * D.t j.1 := by rw [← D.carry, div_mul_cancel₀ _ ht.ne']
  have h3 := (hR j.1).2
  have h4 := mul_le_mul_of_nonneg_right h3 ht.le
  have e : (D.k j.1 / D.t j.1 / √m + √(s j.1) + δ j.1) * D.t j.1 = D.k j.1 * (1 / √m) + (√(s j.1) + δ j.1) * D.t j.1 := by field_simp; ring
  rw [e] at h4; rw [h2] at h1
  have h5 : 0 ≤ L - √(s j.1) - δ j.1 := by
    have : L / D.k j.1 ≤ L := div_le_self hL hk
    have : 0 ≤ D.k j.1 / D.t j.1 / √m := by positivity
    linarith
  have h6 : D.t j.1 ≤ D.q j.1 + D.stay j.1 n + D.ρ j.1 := by unfold Law.t; linarith
  have h7 := mul_le_mul_of_nonneg_left h6 h5
  have e2 : (1 - 1 / D.k j.1) * D.t j.1 * L = L * D.t j.1 - L / D.k j.1 * D.t j.1 := by ring
  rw [e2] at h1; linarith

/-- **The agent**: what is best by its mean, and on each circle the stray that `U` finds worth its cost, up or down by lot. -/
noncomputable def near (Y : ℝ) (hR : Room D L s δ) : ℕ → Rec m L → (Fin m × Bool → Bool) → Act m L δ := fun n h w =>
  ⟨fun j => D.best n h.1.1 (believes h) j + √(pick D s δ Y j.1 n (h.2.1 j.1)) * sgn (w j), fun j => by
    have h1 := abs_le.1 (best_in hR n h.1 (u := believes h) (fun _ => clip_abs (by positivity) _) j)
    have h2 : √(pick D s δ Y j.1 n (h.2.1 j.1)) ≤ √(s j.1) := Real.sqrt_le_sqrt (pick_in (fun i => (hR i).1.2) j.1 n _).2
    have h3 := Real.sqrt_nonneg (pick D s δ Y j.1 n (h.2.1 j.1))
    beta_reduce
    unfold sgn; split_ifs <;> exact abs_le.2 ⟨by linarith, by linarith⟩⟩

/-- **The write**, at every act: what of the pay isn't known beforehand, times what chance did, its own lot and the body's kick. No matrix. -/
noncomputable def jot (D : Law m) (hδ : ∀ i, 0 ≤ δ i) (Y : ℝ) (h : Rec m L) (a : (Fin m × Bool → Bool) → Act m L δ) (o : (Fin m × Bool → Bool) × (Fin m × Bool → Bool) × Bool) : Rec m L :=
  (⟨lands δ (a o.1).1 o.2.1, lands_in hδ _ _⟩, fun i => h.2.1 i + (lot fun w => stray a w (i, true) ^ 2) + δ i ^ 2,
    fun j => h.2.2 j + (sgn o.2.2 * Y - D.pays 0 h.1.1 (a o.1).1 (lands δ (a o.1).1 o.2.1)) * (stray a o.1 j + δ j.1 * sgn (o.2.1 j)))

variable (hR : Room D L s δ) (hY : 0 < Y) (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |D.pays v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2)

lemma near_stray (n) (h : Rec m L) (w j) : stray (near Y hR n h) w j = √(pick D s δ Y j.1 n (h.2.1 j.1)) * sgn (w j) := by
  simp only [stray, near]
  rw [lot_toss, toss_add, toss_const, toss_mul, toss_sgn]; ring

lemma near_cover (n) (h : Rec m L) (o) (i) : (jot D (fun i => (hR i).1.1) Y h (near Y hR n h) o).2.1 i = h.2.1 i + pick D s δ Y i n (h.2.1 i) + δ i ^ 2 := by
  simp only [jot, near_stray, mul_pow, Real.sq_sqrt (pick_in (fun i => (hR i).1.2) i n (h.2.1 i)).1]
  have : ∀ w : Fin m × Bool → Bool, sgn (w (i, true)) ^ 2 = 1 := fun w => by rw [sq, sgn_sq]
  simp only [this, mul_one, lot_const]

lemma miss_step (hz : ∀ (y : Act m L δ) ε, (∑ j, lands δ y.1 ε j * v j) ^ 2 ≤ Y ^ 2 / 4) (i n) (h : Rec m L) :
    ∑ o, (life hY hr Prod.fst (jot D (fun i => (hR i).1.1) Y)).p h (near Y hR n h) o * OnePrice.miss v i (jot D (fun i => (hR i).1.1) Y h (near Y hR n h) o) ≤ OnePrice.miss v i h + 5 / 2 * Y ^ 2 * (pick D s δ Y i n (h.2.1 i) + δ i ^ 2) := by
  rw [life_mean]
  set e := fun i => √(pick D s δ Y i n (h.2.1 i)) with he
  have he2 : e i ^ 2 = pick D s δ Y i n (h.2.1 i) := Real.sq_sqrt (pick_in (fun i => (hR i).1.2) i n _).1
  rw [← he2]
  set a := near Y hR n h with ha
  set u := D.best n h.1.1 (believes h) with hu
  have ea : ∀ w j, (a w).1 j = u j + e j.1 * sgn (w j) := fun _ _ => rfl
  set z := fun w ε => ∑ j, lands δ (a w).1 ε j * v j with hzdef
  set T := fun (s : Bool) (w ε : Fin m × Bool → Bool) => e i * sgn (w (i, s)) + δ i * sgn (ε (i, s)) with hT
  set M := fun s => h.2.2 (i, s) - h.2.1 i * v (i, s) with hM
  have key : ∀ w ε, (1 + D.pays v h.1.1 (a w).1 (lands δ (a w).1 ε) / Y) / 2 * OnePrice.miss v i (jot D (fun i => (hR i).1.1) Y h a (w, ε, true)) + (1 - D.pays v h.1.1 (a w).1 (lands δ (a w).1 ε) / Y) / 2 * OnePrice.miss v i (jot D (fun i => (hR i).1.1) Y h a (w, ε, false)) ≤
      ∑ s, ((M s - (e i ^ 2 + δ i ^ 2) * v (i, s)) ^ 2 + (2 * (M s - (e i ^ 2 + δ i ^ 2) * v (i, s)) * (z w ε * T s w ε) + 5 / 4 * Y ^ 2 * (T s w ε * T s w ε))) := fun w ε => by
    set K := D.pays 0 h.1.1 (a w).1 (lands δ (a w).1 ε) with hK
    have e1 : D.pays v h.1.1 (a w).1 (lands δ (a w).1 ε) = K + z w ε := by
      simp only [hK, hzdef, Law.pays, ← sum_add_distrib]; exact sum_congr rfl fun j _ => by simp only [Pi.zero_apply]; ring
    have e2 : ∀ g, (jot D (fun i => (hR i).1.1) Y h a (w, ε, g)).2.1 i = h.2.1 i + e i ^ 2 + δ i ^ 2 := fun g => by rw [ha, near_cover, he2]
    have e3 : ∀ g s, (jot D (fun i => (hR i).1.1) Y h a (w, ε, g)).2.2 (i, s) = h.2.2 (i, s) + (sgn g * Y - K) * T s w ε := fun g s => by
      simp only [jot, ha, near_stray]; rfl
    simp only [OnePrice.miss, e1, e2, e3, mul_sum, ← sum_add_distrib]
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
  rw [Fintype.sum_bool, OnePrice.miss, Fintype.sum_bool]
  have := sq_nonneg ((e i ^ 2 + δ i ^ 2) * v (i, true)); have := sq_nonneg ((e i ^ 2 + δ i ^ 2) * v (i, false))
  simp only [hM]; linarith

/-- **On each circle it loses what the equation says**, five quarters of it at most, twice for the two directions. -/
theorem near_circle (hv : ∀ j, |v j| ≤ 1 / √m) (hz : ∀ (y : Act m L δ) ε, (∑ j, lands δ y.1 ε j * v j) ^ 2 ≤ Y ^ 2 / 4) (i) (n) (h : Rec m L) (h0 : 0 < h.2.1 i) :
    toll (life hY hr Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) (lackOn D Prod.fst (near Y hR) i v) n h ≤ 5 / 2 * U D s δ Y i n (h.2.1 i) + yet (D.cares i) (fun _ => δ i ^ 2) (pick D s δ Y i) n (h.2.1 i) * (OnePrice.miss v i h - 5 / 2 * Y ^ 2 * h.2.1 i) := by
  refine most (q := D.toil i) (cov := fun h : Rec m L => h.2.1 i) (D.cares_nonneg i) (fun _ => sq_nonneg _) (fun n P hP => ⟨(pick_in (fun i => (hR i).1.2) i n P).1, (pick_best (fun i => (hR i).1.2) i n hP).2⟩) (fun n h hP => ?_) (fun n h o => near_cover hR n h o i) (fun n h _ => miss_step hR hY hr hz i n h) n h h0
  set P := h.2.1 i with hPd
  set b := pick D s δ Y i n P with hb
  have hb0 := (pick_in (D := D) (δ := δ) (Y := Y) (fun i => (hR i).1.2) i n P).1
  have hw := D.cares_nonneg i n
  have hq := mul_nonneg (D.toil_nonneg i n) hb0
  suffices lackOn D Prod.fst (near Y hR) i v n h ≤ 2 * (D.toil i n * b) + D.cares i n * (OnePrice.miss v i h / P ^ 2) by linarith
  have h1 : ∀ w s, ((near Y hR n h w).1 (i, s) - D.best n h.1.1 v (i, s)) ^ 2 = ((D.best n h.1.1 (believes h) (i, s) - D.best n h.1.1 v (i, s)) ^ 2 + b) + 2 * (D.best n h.1.1 (believes h) (i, s) - D.best n h.1.1 v (i, s)) * √b * sgn (w (i, s)) := fun w s => by
    have h3 := sgn_sq (w (i, s)); have h4 := Real.sq_sqrt hb0
    simp only [near]; rw [← hPd, ← hb]; rw [← hb] at h4; linear_combination √b ^ 2 * h3 + h4
  have h2 : lackOn D Prod.fst (near Y hR) i v n h = 2 * (D.toil i n * b) + D.toil i n * ∑ s, (D.best n h.1.1 (believes h) (i, s) - D.best n h.1.1 v (i, s)) ^ 2 := by
    simp only [lackOn, h1]
    rw [lot_mul, lot_sum]
    have : ∀ s, lot (fun w : Fin m × Bool → Bool => ((D.best n h.1.1 (believes h) (i, s) - D.best n h.1.1 v (i, s)) ^ 2 + b) + 2 * (D.best n h.1.1 (believes h) (i, s) - D.best n h.1.1 v (i, s)) * √b * sgn (w (i, s))) = (D.best n h.1.1 (believes h) (i, s) - D.best n h.1.1 v (i, s)) ^ 2 + b := fun s => by
      rw [lot_add, lot_const, lot_mul, lot_toss, toss_sgn, mul_zero, add_zero]
    simp only [this, Fintype.sum_bool]; ring
  rw [h2]
  refine add_le_add le_rfl ?_
  have h5 := (D.den_pos i n).ne'
  have h6 : D.toil i n * ∑ s, (D.best n h.1.1 (believes h) (i, s) - D.best n h.1.1 v (i, s)) ^ 2 = D.cares i n * ∑ s, (believes h (i, s) - v (i, s)) ^ 2 := by
    rw [mul_sum, mul_sum]; refine sum_congr rfl fun s _ => ?_
    simp only [Law.best, Law.cares, Law.toil]; field_simp; ring
  rw [h6]
  refine mul_le_mul_of_nonneg_left ?_ hw
  rw [OnePrice.miss, sum_div]
  refine sum_le_sum fun s _ => (clip_near (hv (i, s))).trans (le_of_eq ?_)
  change (h.2.2 (i, s) / P - v (i, s)) ^ 2 = _
  rw [← hPd]; field_simp
end Near

/-! ### What no agent gets round -/

section Two
variable {m : ℕ} {W H : Type*} [Fintype W] [Nonempty W] {D : Law m} {L Y : ℝ} {δ : Fin m → ℝ} {v v' : Fin m × Bool → ℝ} {i : Fin m}
  (hY : 0 < Y) (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |D.pays v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2) (hr' : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |D.pays v' x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2)
  {b : H → Box (Fin m × Bool) L} {nx : H → (W → Act m L δ) → W × (Fin m × Bool → Bool) × Bool → H}

variable (same : ∀ j : Fin m × Bool, j.1 ≠ i → v' j = v j)

include same in
lemma pays_two (x y z : Fin m × Bool → ℝ) : D.pays v x y z - D.pays v' x y z = acr v v' i z := by
  simp only [Law.pays, ← sum_sub_distrib]
  rw [Fintype.sum_prod_type, sum_eq_single i (fun i' _ hi => sum_eq_zero fun s _ => by rw [same (i', s) hi]; ring) (by simp)]
  exact sum_congr rfl fun s _ => by ring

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
  have e1 : ∀ {v} (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |D.pays v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2) (p : ℝ), p * (life hY hr b nx).p h a (w, ε, true) + p * (life hY hr b nx).p h a (w, ε, false) = (1 / (Fintype.card W : ℝ) * (1 / 2 : ℝ) ^ Fintype.card (Fin m × Bool)) * p := fun hr p => by
    simp only [life, sgn, ite_true, Bool.false_eq_true, ite_false]; ring
  rw [e1 hr p, e1 hr' q, har_mul]; ring

/-- What an act does across is a stray, which is paid for, or is left from where it was, and that fades. -/
lemma across (mid : ∑ s, (v (i, s) + v' (i, s)) * (v (i, s) - v' (i, s)) = 0) (n) (x y : Fin m × Bool → ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) :
    D.k i * (har p q * acr v v' i y ^ 2) ≤ (D.k i - 1) * (har p q * acr v v' i x ^ 2) +
      D.k i ^ 2 * (∑ s, (v (i, s) - v' (i, s)) ^ 2) / (2 * D.t i) * (p * (D.toil i n * ∑ s, (y (i, s) - D.best n x v (i, s)) ^ 2) + q * (D.toil i n * ∑ s, (y (i, s) - D.best n x v' (i, s)) ^ 2)) := by
  have hh := har_nonneg hp hq
  have hk := D.k_ge i; have ht := D.t_pos i
  have hB := D.den_pos i n
  set l := D.ρ i * D.a i / (D.q i + D.stay i n + D.ρ i) with hl
  have l1 : |D.k i * l| ≤ D.k i - 1 := by
    have h1 := mul_le_mul_of_nonneg_left (D.carried i n) (by linarith : 0 ≤ D.k i)
    rw [abs_mul, abs_of_nonneg (by linarith : 0 ≤ D.k i)]; refine h1.trans (le_of_eq ?_); field_simp
  set A := fun s => y (i, s) - D.best n x v (i, s) with hA
  set A' := fun s => y (i, s) - D.best n x v' (i, s) with hA'
  set Δ := fun s => v (i, s) - v' (i, s) with hΔ
  set ξ := (∑ s, (A s + A' s) * Δ s) / 2 with hξ
  have e1 : acr v v' i y = ξ + l * acr v v' i x := by
    have : ∑ s, (A s + A' s) * Δ s = 2 * acr v v' i y - 2 * l * acr v v' i x - D.lead i n / (D.q i + D.stay i n + D.ρ i) * ∑ s, (v (i, s) + v' (i, s)) * (v (i, s) - v' (i, s)) := by
      simp only [acr, mul_sum, ← sum_sub_distrib]; refine sum_congr rfl fun s _ => ?_
      simp only [hA, hA', hΔ, hl, Law.best]; field_simp; ring
    rw [mid, mul_zero, sub_zero] at this
    rw [hξ, this]; ring
  have h1 : D.k i * acr v v' i y ^ 2 ≤ D.k i ^ 2 * ξ ^ 2 + (D.k i - 1) * acr v v' i x ^ 2 := by
    rw [e1]
    set X := acr v v' i x
    set k := D.k i
    set K := k * l with hK
    have k0 : 0 < k := by linarith
    have hK2 : K ^ 2 ≤ (k - 1) ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) l1 2
    have e : k ^ 2 * ξ ^ 2 + (k - 1) * X ^ 2 - k * (ξ + l * X) ^ 2 = k * (k - 1) * ξ ^ 2 - 2 * K * ξ * X + ((k - 1) - K ^ 2 / k) * X ^ 2 := by rw [hK]; field_simp; ring
    rcases eq_or_lt_of_le hk with h | h
    · have hK0 : K = 0 := by have : K ^ 2 ≤ 0 := by rw [← h] at hK2; simpa using hK2
                             exact pow_eq_zero_iff two_ne_zero |>.1 (le_antisymm this (sq_nonneg _))
      rw [hK0, ← h] at e; rw [← h]; linarith
    · have c0 : 0 < k - 1 := by linarith
      have e2 : k * (k - 1) * (k * (k - 1) * ξ ^ 2 - 2 * K * ξ * X + ((k - 1) - K ^ 2 / k) * X ^ 2) = (k * (k - 1) * ξ - K * X) ^ 2 + k * ((k - 1) ^ 2 - K ^ 2) * X ^ 2 := by field_simp; ring
      have h2 : 0 ≤ k * (k - 1) * (k * (k - 1) * ξ ^ 2 - 2 * K * ξ * X + ((k - 1) - K ^ 2 / k) * X ^ 2) := by
        rw [e2]; exact add_nonneg (sq_nonneg _) (mul_nonneg (mul_nonneg k0.le (sub_nonneg.2 hK2)) (sq_nonneg _))
      have h3 := nonneg_of_mul_nonneg_right h2 (mul_pos k0 c0)
      linarith
  have h2 : ξ ^ 2 ≤ (∑ s, (A s + A' s) ^ 2) * (∑ s, Δ s ^ 2) / 4 := by
    have := sum_mul_sq_le_sq_mul_sq univ (fun s => A s + A' s) Δ
    rw [hξ, div_pow]; linarith
  have h3 : har p q * ∑ s, (A s + A' s) ^ 2 ≤ p * ∑ s, A s ^ 2 + q * ∑ s, A' s ^ 2 := by
    simp only [mul_sum, ← sum_add_distrib]; exact sum_le_sum fun s _ => har_sq hp hq
  have hη : 0 ≤ ∑ s, Δ s ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  have h4 : 0 ≤ p * ∑ s, A s ^ 2 + q * ∑ s, A' s ^ 2 := by positivity
  have h5 := mul_le_mul_of_nonneg_left h1 hh
  have h6 := mul_le_mul_of_nonneg_left h2 (mul_nonneg (sq_nonneg (D.k i)) hh)
  have h7 := mul_le_mul_of_nonneg_right h3 (by positivity : 0 ≤ (∑ s, Δ s ^ 2) / 4 * D.k i ^ 2)
  have h8 := mul_le_mul_of_nonneg_right (D.toil_ge i n) (mul_nonneg h4 (by positivity : 0 ≤ (∑ s, Δ s ^ 2) * D.k i ^ 2 / (2 * D.t i)))
  have e3 : D.t i / 2 * ((p * ∑ s, A s ^ 2 + q * ∑ s, A' s ^ 2) * ((∑ s, Δ s ^ 2) * D.k i ^ 2 / (2 * D.t i))) = (p * ∑ s, A s ^ 2 + q * ∑ s, A' s ^ 2) * ((∑ s, Δ s ^ 2) / 4 * D.k i ^ 2) := by field_simp; ring
  rw [e3] at h8
  change D.k i * (har p q * acr v v' i y ^ 2) ≤ (D.k i - 1) * (har p q * acr v v' i x ^ 2) + D.k i ^ 2 * (∑ s, Δ s ^ 2) / (2 * D.t i) * (p * (D.toil i n * ∑ s, A s ^ 2) + q * (D.toil i n * ∑ s, A' s ^ 2))
  have e4 : D.toil i n * ((p * ∑ s, A s ^ 2 + q * ∑ s, A' s ^ 2) * ((∑ s, Δ s ^ 2) * D.k i ^ 2 / (2 * D.t i))) = D.k i ^ 2 * (∑ s, Δ s ^ 2) / (2 * D.t i) * (p * (D.toil i n * ∑ s, A s ^ 2) + q * (D.toil i n * ∑ s, A' s ^ 2)) := by ring
  rw [e4] at h8; linarith

variable (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1)

lemma lackOn_nonneg (D : Law m) (b : H → Box (Fin m × Bool) L) (σ : ℕ → H → W → Act m L δ) (i v n h) : 0 ≤ lackOn D b σ i v n h := lot_nonneg fun _ => mul_nonneg (D.toil_nonneg i n) (sum_nonneg fun _ _ => sq_nonneg _)

include same hb in
/-- **One agent, two worlds**: what it lacks `J` acts on, but for what kicks and its own strays have told it. The strays count by what they cost. -/
theorem two (mid : ∑ s, (v (i, s) + v' (i, s)) * (v (i, s) - v' (i, s)) = 0) (σ : ℕ → H → W → Act m L δ) {η : ℝ} (hη : ∑ s, (v (i, s) - v' (i, s)) ^ 2 = η) : ∀ J n h p q, 0 ≤ p → 0 ≤ q → J < n →
    har p q * (D.cares i (n - 1 - J) * η) ≤ p * mean (life hY hr b nx) σ (lackOn D b σ i v) J n h + q * mean (life hY hr' b nx) σ (lackOn D b σ i v') J n h +
      D.cares i (n - 1 - J) * η * (har p q * (((D.k i - 1) * acr v v' i (b h).1 ^ 2 + J * (D.k i * (δ i ^ 2 * η))) / (3 * Y ^ 2)) +
        D.k i ^ 2 * η / (6 * Y ^ 2 * D.t i) * (p * ∑ j ∈ range J, mean (life hY hr b nx) σ (lackOn D b σ i v) j n h + q * ∑ j ∈ range J, mean (life hY hr' b nx) σ (lackOn D b σ i v') j n h))
  | _, 0, _, _, _, _, _, hj => by omega
  | 0, n + 1, h, p, q, hp, hq, _ => by
    have hη0 : 0 ≤ η := by rw [← hη]; exact sum_nonneg fun _ _ => sq_nonneg _
    have hh := har_nonneg hp hq
    have hw := D.cares_nonneg i n
    simp only [mean, Nat.add_sub_cancel, Nat.sub_zero, range_zero, sum_empty, mul_zero, add_zero, Nat.cast_zero, zero_mul]
    have h1 : har p q * (D.cares i n * η) ≤ p * lackOn D b σ i v n h + q * lackOn D b σ i v' n h := by
      rw [lackOn, lackOn, ← lot_mul, ← lot_mul, ← lot_add, ← lot_const (W := W) (har p q * (D.cares i n * η))]
      refine lot_le fun w => ?_
      have h2 := (D.den_pos i n).ne'
      have h3 : D.cares i n * η = D.toil i n * ∑ s, (D.best n (b h).1 v' (i, s) - D.best n (b h).1 v (i, s)) ^ 2 := by
        rw [← hη, mul_sum, mul_sum]; refine sum_congr rfl fun s _ => ?_
        simp only [Law.cares, Law.best, Law.toil]; field_simp; ring
      rw [h3, mul_left_comm (har p q), mul_left_comm p, mul_left_comm q, ← mul_add]
      refine mul_le_mul_of_nonneg_left ?_ (D.toil_nonneg i n)
      simp only [mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun s _ => ?_
      have h4 := har_sq hp hq (x := (σ n h w).1 (i, s) - D.best n (b h).1 v (i, s)) (y := -((σ n h w).1 (i, s) - D.best n (b h).1 v' (i, s)))
      rw [neg_sq] at h4; refine le_trans (le_of_eq ?_) h4; ring
    have hk := sub_nonneg.2 (D.k_ge i)
    have h5 : 0 ≤ D.cares i n * η * (har p q * ((D.k i - 1) * acr v v' i (b h).1 ^ 2 / (3 * Y ^ 2))) := by positivity
    linarith
  | J + 1, n + 1, h, p, q, hp, hq, hj => by
    have hη0 : 0 ≤ η := by rw [← hη]; exact sum_nonneg fun _ _ => sq_nonneg _
    have hh := har_nonneg hp hq
    have hk := sub_nonneg.2 (D.k_ge i)
    have ht := D.t_pos i
    set G := D.cares i (n - 1 - J) * η with hG
    have hG0 : 0 ≤ G := mul_nonneg (D.cares_nonneg i _) hη0
    set a := σ n h with ha
    set Lv := life hY hr b nx with hLv
    set Lv' := life hY hr' b nx with hLv'
    set κ := D.k i ^ 2 * η / (6 * Y ^ 2 * D.t i) with hκ
    set Z := lot fun w => toss fun ε => acr v v' i (lands δ (a w).1 ε) ^ 2 with hZ
    have ih := sum_le_sum fun o (_ : o ∈ univ) => two mid σ hη J n (nx h a o) (p * Lv.p h a o) (q * Lv'.p h a o) (mul_nonneg hp (Lv.nn _ _ _)) (mul_nonneg hq (Lv'.nn _ _ _)) (by omega)
    simp only [← hG, ← hLv, ← hLv', ← hκ, hb] at ih
    have s1 : ∀ f g : W × (Fin m × Bool → Bool) × Bool → ℝ, ∑ o, (p * Lv.p h a o * f o + q * Lv'.p h a o * g o) = p * ∑ o, Lv.p h a o * f o + q * ∑ o, Lv'.p h a o * g o := fun f g => by
      simp only [sum_add_distrib, mul_sum, mul_assoc]
    have s2 : ∀ A E F : W × (Fin m × Bool → Bool) × Bool → ℝ, ∑ o, (A o + G * (E o + κ * F o)) = ∑ o, A o + G * (∑ o, E o + κ * ∑ o, F o) := fun A E F => by simp only [sum_add_distrib, mul_sum, mul_add]
    have low := har_low (δ := δ) (b := b) (nx := nx) hY hr hr' same h a hp hq
    have up := har_up (b := b) (nx := nx) hY hr hr' h a hp hq (G := fun w ε => ((D.k i - 1) * acr v v' i (lands δ (a w).1 ε) ^ 2 + J * (D.k i * (δ i ^ 2 * η))) / (3 * Y ^ 2)) (fun _ _ => by have := D.k_ge i; positivity)
    have e1 : (lot fun w => toss fun ε => ((D.k i - 1) * acr v v' i (lands δ (a w).1 ε) ^ 2 + J * (D.k i * (δ i ^ 2 * η))) / (3 * Y ^ 2)) = ((D.k i - 1) * Z + J * (D.k i * (δ i ^ 2 * η))) / (3 * Y ^ 2) := by
      have : ∀ w ε, ((D.k i - 1) * acr v v' i (lands δ (a w).1 ε) ^ 2 + J * (D.k i * (δ i ^ 2 * η))) / (3 * Y ^ 2) = (D.k i - 1) / (3 * Y ^ 2) * acr v v' i (lands δ (a w).1 ε) ^ 2 + J * (D.k i * (δ i ^ 2 * η)) / (3 * Y ^ 2) := fun w ε => by ring
      simp only [this, toss_add, toss_mul, toss_const, lot_add, lot_mul, lot_const]; ring
    rw [← hZ, ← hLv, ← hLv'] at low
    rw [e1, ← hLv, ← hLv'] at up
    have e2 : Z = (lot fun w => acr v v' i (a w).1 ^ 2) + δ i ^ 2 * η := by simp only [hZ, toss_acr, hη, lot_add, lot_const]
    have fade : D.k i * (har p q * lot fun w => acr v v' i (a w).1 ^ 2) ≤ (D.k i - 1) * (har p q * acr v v' i (b h).1 ^ 2) + D.k i ^ 2 * η / (2 * D.t i) * (p * lackOn D b σ i v n h + q * lackOn D b σ i v' n h) := by
      have h1 := lot_le fun w => across (D := D) (i := i) mid n (b h).1 (a w).1 hp hq
      rw [hη] at h1
      simp only [lot_mul, lot_add, lot_const] at h1
      simp only [lackOn, lot_mul]; exact h1
    have e3 : ∀ (L : Life H (W → Act m L δ) (W × (Fin m × Bool → Bool) × Bool)) (e : ℕ → H → ℝ), ∑ j ∈ range (J + 1), mean L σ e j (n + 1) h = ∑ o, L.p h a o * ∑ j ∈ range J, mean L σ e j n (L.next h a o) + e n h := fun L e => by
      rw [sum_range_succ']; congr 1
      simp only [mean, mul_sum]; exact sum_comm
    rw [e3, e3, show n + 1 - 1 - (J + 1) = n - 1 - J by omega, ← hG]
    change _ ≤ p * ∑ o, Lv.p h a o * mean Lv σ (lackOn D b σ i v) J n (nx h a o) + q * ∑ o, Lv'.p h a o * mean Lv' σ (lackOn D b σ i v') J n (nx h a o) + _
    have ih2 : (∑ o, har (p * Lv.p h a o) (q * Lv'.p h a o)) * G ≤ p * ∑ o, Lv.p h a o * mean Lv σ (lackOn D b σ i v) J n (nx h a o) + q * ∑ o, Lv'.p h a o * mean Lv' σ (lackOn D b σ i v') J n (nx h a o) +
        G * (har p q * (((D.k i - 1) * Z + J * (D.k i * (δ i ^ 2 * η))) / (3 * Y ^ 2)) + κ * (p * ∑ o, Lv.p h a o * ∑ j ∈ range J, mean Lv σ (lackOn D b σ i v) j n (nx h a o) + q * ∑ o, Lv'.p h a o * ∑ j ∈ range J, mean Lv' σ (lackOn D b σ i v') j n (nx h a o))) := by
      rw [← s1, ← s1]
      rw [sum_mul]
      refine ih.trans ((le_of_eq (s2 _ _ _)).trans ?_)
      exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (add_le_add up le_rfl) hG0)
    have h1 := (mul_le_mul_of_nonneg_right low hG0).trans ih2
    have h2 := mul_le_mul_of_nonneg_left fade (by positivity : 0 ≤ G / (3 * Y ^ 2))
    rw [e2] at h1
    have e4 : G / (3 * Y ^ 2) * (D.k i ^ 2 * η / (2 * D.t i) * (p * lackOn D b σ i v n h + q * lackOn D b σ i v' n h)) = G * κ * (p * lackOn D b σ i v n h + q * lackOn D b σ i v' n h) := by rw [hκ]; field_simp; ring
    rw [mul_add (G / (3 * Y ^ 2)), e4] at h2
    push_cast
    refine le_of_sub_nonneg ?_
    have h3 := add_le_add h1 h2
    refine le_trans (sub_nonneg.2 h3) (le_of_eq ?_)
    change _ = p * _ + q * _ + G * (_ + κ * (p * (∑ o, Lv.p h a o * ∑ j ∈ range J, mean Lv σ (lackOn D b σ i v) j n (nx h a o) + lackOn D b σ i v n h) + q * (∑ o, Lv'.p h a o * ∑ j ∈ range J, mean Lv' σ (lackOn D b σ i v') j n (nx h a o) + lackOn D b σ i v' n h))) - _
    ring
end Two

/-! ### Over beliefs -/

section Prior
open MeasureTheory

/-- **Beliefs**, one for each of finitely many records `o`, each with its weight in it: `g o t` is how likely record and world are together. One record and `g = 1` is the prior; what the density looks like is free, circles may hang together in it. -/
structure Beliefs {m : ℕ} {O : Type*} [Fintype O] (g : O → (Fin m → Circle) → ℝ) : Prop where
  cont : ∀ o, Continuous (g o)
  nn : ∀ o t, 0 ≤ g o t
  one : ∑ o, ∫ t, g o t ∂even m = 1

/-- What a belief has in common with itself, circle `i` turned by `u`, in the mean over records: `1 / 2` if it can't tell them apart. -/
noncomputable def common {m : ℕ} {O : Type*} [Fintype O] (g : O → (Fin m → Circle) → ℝ) (i : Fin m) (u : Circle) : ℝ := ∑ o, ∫ t, har (g o t) (g o (turnBy i u * t)) ∂even m

/-- **What the beliefs know of circle `i`, whatever told them**: no more than coverage `T` would tell, by how well a turn can be told. For small turns `T / Y²` is the Fisher information; for a normal belief its precision. -/
def Knows {m : ℕ} {O : Type*} [Fintype O] (Y : ℝ) (g : O → (Fin m → Circle) → ℝ) (i : Fin m) (T : ℝ) : Prop := ∀ u : Circle, 1 / 2 - T / (8 * Y ^ 2) * (‖(u : ℂ) - 1‖ ^ 2 / m) ≤ common g i u

lemma har_half {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) : har p q ≤ (p + q) / 4 := by
  rcases (add_nonneg hp hq).eq_or_lt with h | h
  · rw [har, ← h]; simp
  · rw [har, div_le_iff₀ h]; nlinarith [sq_nonneg (p - q)]
lemma har_first {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) : har p q ≤ p := by
  rcases (add_nonneg hp hq).eq_or_lt with h | h
  · rw [har, ← h]; simpa using hp
  · rw [har, div_le_iff₀ h]; nlinarith [mul_nonneg hp hp]

variable {m : ℕ} {W O : Type} {H : Type*} [Fintype W] [Nonempty W] [Fintype O] {D : Law m} {L Y : ℝ} {δ s : Fin m → ℝ} {g : O → (Fin m → Circle) → ℝ}

lemma turned {F : (Fin m → Circle) → ℝ} (hF : Continuous F) (a : Fin m → Circle) : Continuous fun t => F (a * t) := hF.comp (continuous_const.mul continuous_id)

lemma har_fine {F : (Fin m → Circle) → ℝ} (hF : Continuous F) (nn : ∀ t, 0 ≤ F t) (a : Fin m → Circle) : Integrable (fun t => har (F t) (F (a * t))) (even m) := by
  have h1 := turned hF a
  refine Integrable.mono' (fine ((hF.add h1).div_const 4)) ?_ (ae_of_all _ fun t => ?_)
  · unfold har; exact ((hF.mul h1).measurable.div (hF.add h1).measurable).aestronglyMeasurable
  · rw [Real.norm_eq_abs, abs_of_nonneg (har_nonneg (nn _) (nn _))]; exact har_half (nn _) (nn _)

lemma common_le (hg : Beliefs g) (i u) : common g i u ≤ 1 / 2 := by
  have h1 : ∀ o, ∫ t, har (g o t) (g o (turnBy i u * t)) ∂even m ≤ 1 / 2 * ∫ t, g o t ∂even m := fun o => by
    refine (integral_mono (har_fine (hg.cont o) (hg.nn o) _) (((fine (hg.cont o)).add (fine (turned (hg.cont o) (turnBy i u)))).div_const 4) fun t => har_half (hg.nn o _) (hg.nn o _)).trans (le_of_eq ?_)
    simp only [Pi.add_apply]
    rw [integral_div, integral_add (fine (hg.cont o)) (fine (turned (hg.cont o) (turnBy i u))), integral_mul_left_eq_self (g o) (turnBy i u)]; ring
  refine (sum_le_sum fun o _ => h1 o).trans (le_of_eq ?_)
  rw [← mul_sum, hg.one, mul_one]

/-- The even prior: one record, and nothing known. -/
lemma even_beliefs : Beliefs (fun (_ : Unit) (_ : Fin m → Circle) => (1 : ℝ)) := ⟨fun _ => continuous_const, fun _ _ => zero_le_one, by simp⟩
lemma even_knows (Y : ℝ) (i : Fin m) : Knows Y (fun (_ : Unit) (_ : Fin m → Circle) => (1 : ℝ)) i 0 := fun u => by
  have : har 1 1 = 1 / 2 := by norm_num [har]
  simp [common, this]

/-- Two worlds, each read as the other turned. -/
lemma share_out {F G e : (Fin m → Circle) → ℝ} (cF : Continuous F) (cG : Continuous G) (he : Integrable e (even m)) (a : Fin m → Circle) {w z : ℝ} (h : ∀ t, w * e t ≤ F t + F (a * t) + z * (G t + G (a * t))) :
    w * ∫ t, e t ∂even m ≤ 2 * ∫ t, F t ∂even m + z * (2 * ∫ t, G t ∂even m) := by
  have c1 := turned cF a; have c2 := turned cG a
  have h1 := integral_mono (μ := even m) (he.const_mul w) (((fine cF).add (fine c1)).add (((fine cG).add (fine c2)).const_mul z)) h
  simp only [Pi.add_apply] at h1
  rw [integral_const_mul, integral_add (f := fun t => F t + F (a * t)) (g := fun t => z * (G t + G (a * t))) ((fine cF).add (fine c1)) (((fine cG).add (fine c2)).const_mul z), integral_add (fine cF) (fine c1), integral_const_mul, integral_add (fine cG) (fine c2),
    integral_mul_left_eq_self F a, integral_mul_left_eq_self G a] at h1
  linarith

variable (hY : 0 < Y) (hr : ∀ (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |D.pays (dir t) x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2)

include hr in
/-- The world turned round shows how much of the pay can hang on the target. -/
lemma part (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Act m L δ) (ε) : |∑ j, lands δ y.1 ε j * dir t j| ≤ Y / 2 := by
  let u : Circle := ⟨-1, mem_sphere_zero_iff_norm.2 (by simp)⟩
  have hu : (u : ℂ) = -1 := rfl
  have h0 : ∀ j, dir (fun i => u * t i) j = -dir t j := fun j => by
    simp only [dir, Circle.coe_mul, hu]; split_ifs <;> simp [neg_div]
  have h1 := abs_le.1 (hr t x y ε)
  have h2 := abs_le.1 (hr (fun i => u * t i) x y ε)
  have e : D.pays (dir t) x.1 y.1 (lands δ y.1 ε) - D.pays (dir fun i => u * t i) x.1 y.1 (lands δ y.1 ε) = 2 * ∑ j, lands δ y.1 ε j * dir t j := by
    simp only [Law.pays, ← sum_sub_distrib, h0, mul_sum]; exact sum_congr rfl fun j _ => by ring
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

lemma p_cont (h a) (o : W × (Fin m × Bool → Bool) × Bool) : Continuous fun t : Fin m → Circle => (life hY (hr t) b nx).p h a o := by
  have h1 := fun j => dir_cont (m := m) j
  simp only [life, Law.pays]; fun_prop

lemma life_cont (σ : ℕ → H → W → Act m L δ) {e : (Fin m → Circle) → ℕ → H → ℝ} (he : ∀ n h, Continuous fun t => e t n h) : ∀ j n h, Continuous fun t => mean (life hY (hr t) b nx) σ (e t) j n h
  | _, 0, _ => by simpa [mean] using continuous_const
  | 0, n + 1, h => he n h
  | j + 1, n + 1, h => continuous_finsetSum _ fun o _ => (p_cont hY hr h (σ n h) o).mul (life_cont σ he j n (nx h (σ n h) o))

lemma on_cont (σ : ℕ → H → W → Act m L δ) (i n h) : Continuous fun t : Fin m → Circle => lackOn D b σ i (dir t) n h := by
  have h1 := fun s => dir_cont (m := m) (i, s)
  unfold lackOn lot Law.best; fun_prop

lemma mean_nn {v : Fin m × Bool → ℝ} (hr : ∀ (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |D.pays v x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2) (σ : ℕ → H → W → Act m L δ) {e : ℕ → H → ℝ} (he : ∀ n h, 0 ≤ e n h) : ∀ j n h, 0 ≤ mean (life hY hr b nx) σ e j n h
  | _, 0, _ => by simp [mean]
  | 0, n + 1, h => he n h
  | j + 1, n + 1, _ => sum_nonneg fun _ _ => mul_nonneg ((life hY hr b nx).nn _ _ _) (mean_nn hr σ he j n _)

/-- **What any agent lacks on a circle, `J` acts on from any beliefs**: what was known, what the kicks have told since, and what it has paid for. -/
theorem act_owes (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (hg : Beliefs g) (h : O → H) (σ : ℕ → H → W → Act m L δ) {J N : ℕ} (hJ : J < N) (i) {T B : ℝ} (hT0 : 0 ≤ T) (hT : Knows Y g i T)
    (hB0 : 0 ≤ B) (hB : ∑ o, ∫ t, g o t * ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) j N (h o) ∂even m ≤ B) :
    3 / (16 * D.k i) * (D.cares i (N - 1 - J) * (Y ^ 2 / (m * Y ^ 2 / 2 + 3 / 4 * T + 2 * D.k i / D.t i * B + J * δ i ^ 2))) ≤ ∑ o, ∫ t, g o t * mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) J N (h o) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hk := D.k_ge i; have ht := D.t_pos i
  have hk0 : 0 < D.k i := by linarith
  set F := m * Y ^ 2 / 2 + 3 / 4 * T + 2 * D.k i / D.t i * B + J * δ i ^ 2 with hF
  have hF0 : m * Y ^ 2 / 2 ≤ F := by
    have h1 : 0 ≤ 2 * D.k i / D.t i * B := by positivity
    have h2 : 0 ≤ J * δ i ^ 2 := by positivity
    rw [hF]; linarith
  have hFp : 0 < F := lt_of_lt_of_le (by positivity) hF0
  set η := 3 / 2 * (Y ^ 2 / (D.k i * F)) with hη
  have hη0 : 0 ≤ η := by positivity
  have hηF : η * (D.k i * F) = 3 / 2 * Y ^ 2 := by rw [hη]; field_simp
  obtain ⟨u, hu⟩ := point (s := η * m) (by positivity) (by
    have h1 : η * F ≤ 3 / 2 * Y ^ 2 := by rw [← hηF]; exact mul_le_mul_of_nonneg_left (by nlinarith) hη0
    have h2 := (mul_le_mul_of_nonneg_left hF0 hη0).trans h1
    have h3 : 0 < Y ^ 2 := by positivity
    by_contra h4
    nlinarith)
  have hTu := hT u
  rw [hu, mul_div_cancel_right₀ _ hm'.ne'] at hTu
  have hcu := common_le hg i u
  set M := fun o t => mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) J N (h o) with hM
  set S := fun o t => ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) j N (h o) with hS
  have cM : ∀ o, Continuous (M o) := fun o => life_cont hY hr σ (on_cont σ i) J N (h o)
  have cS : ∀ o, Continuous (S o) := fun o => continuous_finsetSum _ fun j _ => life_cont hY hr σ (on_cont σ i) j N (h o)
  set G := D.cares i (N - 1 - J) * η with hG
  have hG0 : 0 ≤ G := mul_nonneg (D.cares_nonneg i _) hη0
  set κ := D.k i ^ 2 * η / (6 * Y ^ 2 * D.t i) with hκ
  set X := ((D.k i - 1) * (m * Y ^ 2 / 2 * η) + J * (D.k i * (δ i ^ 2 * η))) / (3 * Y ^ 2) with hX
  have hX0 : 0 ≤ X := by have := sub_nonneg.2 hk; positivity
  have key : ∀ o, G * (1 - X) * ∫ t, har (g o t) (g o (turnBy i u * t)) ∂even m ≤ 2 * ∫ t, g o t * M o t ∂even m + G * κ * (2 * ∫ t, g o t * S o t ∂even m) := fun o => by
    refine share_out ((hg.cont o).mul (cM o)) ((hg.cont o).mul (cS o)) (har_fine (hg.cont o) (hg.nn o) _) (turnBy i u) fun t => ?_
    have hL := box_le hY hr hm (b (h o)) (σ 0 (h o) (Classical.arbitrary W))
    have len := turn_len hm t i u
    rw [hu, mul_div_cancel_right₀ _ hm'.ne'] at len
    have mid : ∑ s, (dir t (i, s) + dir (turnBy i u * t) (i, s)) * (dir t (i, s) - dir (turnBy i u * t) (i, s)) = 0 := by
      have h1 := dir_on hm t i; have h2 := dir_on hm (turnBy i u * t) i
      rw [Fintype.sum_bool]; linear_combination h1 - h2
    have h1 := two hY (hr t) (hr (turnBy i u * t)) (b := b) (nx := nx) (fun j hj => turn_off t i u hj) hb mid σ len J N (h o) (g o t) (g o (turnBy i u * t)) (hg.nn o _) (hg.nn o _) hJ
    have h2 : acr (dir t) (dir (turnBy i u * t)) i (b (h o)).1 ^ 2 ≤ m * Y ^ 2 / 2 * η := by
      have h3 := sum_mul_sq_le_sq_mul_sq univ (fun s => (b (h o)).1 (i, s)) (fun s => dir t (i, s) - dir (turnBy i u * t) (i, s))
      rw [len] at h3
      refine h3.trans (mul_le_mul_of_nonneg_right ?_ hη0)
      have h4 := fun s => sq_le_sq' (abs_le.1 ((b (h o)).2 (i, s))).1 (abs_le.1 ((b (h o)).2 (i, s))).2
      rw [Fintype.sum_bool]
      have h5 : 4 * L ^ 2 ≤ 4 * m * L ^ 2 := by nlinarith [sq_nonneg L]
      have h6 : Y ^ 2 ≤ m * Y ^ 2 := by nlinarith [sq_nonneg Y]
      linarith [h4 true, h4 false]
    have hh := har_nonneg (hg.nn o t) (hg.nn o (turnBy i u * t))
    have h3 : har (g o t) (g o (turnBy i u * t)) * (((D.k i - 1) * acr (dir t) (dir (turnBy i u * t)) i (b (h o)).1 ^ 2 + J * (D.k i * (δ i ^ 2 * η))) / (3 * Y ^ 2)) ≤ har (g o t) (g o (turnBy i u * t)) * X :=
      mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (add_le_add (mul_le_mul_of_nonneg_left h2 (sub_nonneg.2 hk)) le_rfl) (by positivity)) hh
    have h4 := mul_le_mul_of_nonneg_left h3 hG0
    simp only [Pi.mul_apply]
    change har (g o t) (g o (turnBy i u * t)) * G ≤ g o t * M o t + g o (turnBy i u * t) * M o (turnBy i u * t) + G * (_ + κ * (g o t * S o t + g o (turnBy i u * t) * S o (turnBy i u * t))) at h1
    linarith
  have tot := sum_le_sum fun o (_ : o ∈ univ) => key o
  rw [← mul_sum, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum] at tot
  change G * (1 - X) * common g i u ≤ 2 * ∑ o, ∫ t, g o t * M o t ∂even m + G * κ * (2 * ∑ o, ∫ t, g o t * S o t ∂even m) at tot
  have hκ0 : 0 ≤ κ := by positivity
  have h2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hB zero_le_two) (mul_nonneg hG0 hκ0)
  change G * κ * (2 * ∑ o, ∫ t, g o t * S o t ∂even m) ≤ G * κ * (2 * B) at h2
  have h3 := mul_le_mul_of_nonneg_left hTu hG0
  have h4 := mul_le_mul_of_nonneg_left hcu (mul_nonneg hG0 hX0)
  have h5 : T / (8 * Y ^ 2) * η + X / 2 + 2 * κ * B ≤ 1 / 4 := by
    have e1 : T / (8 * Y ^ 2) * η + X / 2 + 2 * κ * B = η / (6 * Y ^ 2) * (3 / 4 * T + (D.k i - 1) * (m * Y ^ 2 / 2) + D.k i * (J * δ i ^ 2) + D.k i * (2 * D.k i / D.t i * B)) := by rw [hX, hκ]; field_simp; ring
    have e2 : η / (6 * Y ^ 2) * (D.k i * F) = 1 / 4 := by rw [div_mul_eq_mul_div, hηF]; field_simp; norm_num
    rw [e1, ← e2]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    have h6 := mul_nonneg (sub_nonneg.2 hk) hT0
    have h7 : 0 ≤ m * Y ^ 2 := by positivity
    rw [hF]; linarith
  have h6 := mul_le_mul_of_nonneg_left h5 hG0
  have e4 : 3 / (16 * D.k i) * (D.cares i (N - 1 - J) * (Y ^ 2 / F)) = G / 8 := by rw [hG, hη]; field_simp; ring
  rw [e4]
  change G / 8 ≤ ∑ o, ∫ t, g o t * M o t ∂even m
  linarith

/-- What a circle's worth of the equation is beside what any agent loses there. -/
noncomputable def times (k : ℝ) : ℝ := 22 / 3 * k + 17 / 2 * k ^ 3

/-- **From any beliefs no agent gets below the equation on any circle**, at `P = 2 m Y² + T`. -/
theorem circle_owes (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (hg : Beliefs g) (h : O → H) (σ : ℕ → H → W → Act m L δ) (N i) {T : ℝ} (hT0 : 0 ≤ T) (hT : Knows Y g i T) (hs : 1 / (m * D.t i ^ 2) ≤ s i) :
    U D s δ Y i N (2 * m * Y ^ 2 + T) ≤ times (D.k i) * ∑ o, ∫ t, g o t * toll (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) N (h o) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hk := D.k_ge i; have ht := D.t_pos i
  have hk0 : 0 < D.k i := by linarith
  have hs0 : 0 < s i := lt_of_lt_of_le (by positivity) hs
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp [U, owe, toll]
  set I := fun j => ∑ o, ∫ t, g o t * mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) j N (h o) ∂even m with hI
  have iv : ∀ n, ∑ o, ∫ t, g o t * ∑ j ∈ range n, mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) j N (h o) ∂even m = ∑ j ∈ range n, I j := fun n => by
    rw [hI, sum_comm]; refine sum_congr rfl fun o _ => ?_
    simp only [mul_sum]
    exact integral_finsetSum (f := fun j t => g o t * mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) j N (h o)) _ fun j _ => fine ((hg.cont o).mul (life_cont hY hr σ (on_cont σ i) j N (h o)))
  have I0 : ∀ j, 0 ≤ I j := fun j => sum_nonneg fun o _ => integral_nonneg fun t => mul_nonneg (hg.nn o t) (mean_nn hY (hr t) σ (lackOn_nonneg D b σ i _) j N (h o))
  set B := ∑ j ∈ range N, I j with hB
  have hB0 : 0 ≤ B := sum_nonneg fun j _ => I0 j
  have eB : ∑ o, ∫ t, g o t * toll (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) N (h o) ∂even m = B := by
    rw [hB, ← iv]; refine sum_congr rfl fun o _ => ?_; congr 1; funext t; rw [toll_mean]
  rw [eB]
  set P := 2 * m * Y ^ 2 + T with hP
  have hY2 : 0 < m * Y ^ 2 := by positivity
  have hP0 : 0 < P := by linarith
  obtain ⟨V, V1, V2, V3⟩ := D.cares_ok i
  have V0 : 0 ≤ V := (D.cares_nonneg i 0).trans (V1 0)
  set a := 2 * D.k i / D.t i with ha
  have ha0 : 0 ≤ a := by positivity
  set F0 := m * Y ^ 2 / 2 + 3 / 4 * T with hF0
  have hF : 0 < F0 := by positivity
  have first : V * (Y ^ 2 / P) ≤ 8 * D.k i ^ 3 * B := by
    have h1 := act_owes hY hr hb hm hg h σ hN i hT0 hT le_rfl (by simp)
    have h2 : I 0 ≤ B := single_le_sum (f := I) (fun j _ => I0 j) (mem_range.2 hN)
    simp only [Nat.sub_zero, mul_zero, Nat.cast_zero, zero_mul, add_zero] at h1
    have h3 := mul_le_mul_of_nonneg_left (h1.trans h2) (by positivity : 0 ≤ 8 * D.k i ^ 3)
    refine le_trans ?_ h3
    have h4 : Y ^ 2 / P ≤ 3 / 4 * (Y ^ 2 / F0) := by
      rw [← mul_div_assoc, div_le_div_iff₀ hP0 hF]; nlinarith [mul_nonneg (sq_nonneg Y) hT0, mul_nonneg (sq_nonneg Y) hY2.le]
    have h5 := mul_le_mul (V3 (N - 1)) h4 (by positivity) (by have := D.cares_nonneg i (N - 1); positivity)
    refine h5.trans (le_of_eq ?_)
    field_simp; ring
  have rest : 3 / (16 * D.k i) * run (D.cares i) (Y ^ 2) (fun _ => δ i ^ 2) N (P + a * B) ≤ B := by
    rw [run_sum, hB, mul_sum]
    refine sum_le_sum fun J hJ => le_trans ?_ (act_owes hY hr hb hm hg h σ (mem_range.1 hJ) i hT0 hT hB0 ((iv J).le.trans (sum_le_sum_of_subset_of_nonneg (range_subset_range.2 (mem_range.1 hJ).le) fun k _ _ => I0 k)))
    refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (D.cares_nonneg i _)) (by positivity)
    rw [sum_const, card_range, nsmul_eq_mul]
    refine div_le_div_of_nonneg_left (sq_nonneg Y) (by positivity) ?_
    rw [hP]; linarith
  have h1 := least_any (q := D.toil i) (w := D.cares i) (r := Y ^ 2) (f := fun _ => δ i ^ 2) (s := s i) (D.toil_nonneg i) (D.cares_nonneg i) (sq_nonneg _) (fun _ => sq_nonneg _) hs0 V1 (D.toil_le i) hP0 ha0 (by positivity) hB0 rest
  have h2 : V * (Y ^ 2 / P) / s i ≤ D.k i ^ 2 / (4 * m) * D.t i * m := by
    have h3 : Y ^ 2 / P ≤ 1 / (2 * m) := by rw [div_le_div_iff₀ hP0 (by positivity)]; rw [hP]; linarith
    rw [div_le_iff₀ hs0]
    calc _ ≤ D.k i ^ 2 / (2 * D.t i) * (1 / (2 * m)) := mul_le_mul V2 h3 (by positivity) (by positivity)
      _ = D.k i ^ 2 / (4 * m) * D.t i * m * (1 / (m * D.t i ^ 2)) := by field_simp; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left hs (by positivity)
  refine h1.trans ?_
  have h3 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (add_le_add (le_refl (D.t i)) h2) ha0) hB0
  have e : 1 / (3 / (16 * D.k i)) = 16 / 3 * D.k i := by field_simp
  have e2 : (D.t i + D.k i ^ 2 / (4 * m) * D.t i * m) * a = 2 * D.k i + D.k i ^ 3 / 2 := by rw [ha]; field_simp; ring
  rw [e2] at h3
  rw [e, times, add_mul (_ * a)]; linarith

lemma times_mono {k K : ℝ} (h0 : 0 ≤ k) (h : k ≤ K) : times k ≤ times K := by
  have := pow_le_pow_left₀ h0 h 3
  unfold times; linarith

/-- **From any beliefs any agent loses the equation**, summed over the circles, Bayes too: whatever it records, asks or draws, and whatever told it what it knows. The factor hangs on what is carried over from act to act, and on neither the kicks, the length of life, the size of the body nor what is known. -/
theorem floor (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (hg : Beliefs g) (h : O → H) (σ : ℕ → H → W → Act m L δ) (N) {T : Fin m → ℝ} (hT0 : ∀ i, 0 ≤ T i) (hT : ∀ i, Knows Y g i (T i)) (hs : ∀ i, 1 / (m * D.t i ^ 2) ≤ s i) {K : ℝ} (hK : ∀ i, D.k i ≤ K) :
    ∑ i, U D s δ Y i N (2 * m * Y ^ 2 + T i) ≤ times K * ∑ o, ∫ t, g o t * (D.tells δ (dir t) N (b (h o)).1 - earn (life hY (hr t) b nx) σ N (h o)) ∂even m := by
  have e : ∀ o t, D.tells δ (dir t) N (b (h o)).1 - earn (life hY (hr t) b nx) σ N (h o) = ∑ i, toll (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) N (h o) := fun o t => lacks_on hY (hr t) hb σ N (h o)
  have ct : ∀ i o, Continuous fun t => g o t * toll (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) N (h o) := fun i o => by
    simp only [toll_mean]; exact (hg.cont o).mul (continuous_finsetSum _ fun j _ => life_cont hY hr σ (on_cont σ i) j N (h o))
  have e2 : ∑ o, ∫ t, g o t * (D.tells δ (dir t) N (b (h o)).1 - earn (life hY (hr t) b nx) σ N (h o)) ∂even m = ∑ i, ∑ o, ∫ t, g o t * toll (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) N (h o) ∂even m := by
    rw [sum_comm]; refine sum_congr rfl fun o _ => ?_
    simp only [e, mul_sum]; exact integral_finsetSum _ fun i _ => fine (ct i o)
  rw [e2, mul_sum]
  refine sum_le_sum fun i _ => (circle_owes hY hr hb hm hg h σ N i (hT0 i) (hT i) (hs i)).trans (mul_le_mul_of_nonneg_right (times_mono (by linarith [D.k_ge i]) (hK i)) ?_)
  refine sum_nonneg fun o _ => integral_nonneg fun t => mul_nonneg (hg.nn o t) ?_
  rw [toll_mean]; exact sum_nonneg fun j _ => mean_nn hY (hr t) σ (lackOn_nonneg D b σ i _) j N (h o)

/-! What told it doesn't matter: a place come to tells of a turn by how far across it lies, whether a lot, the kick or the mean brought it there. -/

/-- The beliefs one act on: the lot, the kick and the pay are on the record. -/
noncomputable def onward (hY : 0 < Y) (hr : ∀ (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |D.pays (dir t) x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2) (b : H → Box (Fin m × Bool) L) (nx : H → (W → Act m L δ) → W × (Fin m × Bool → Bool) × Bool → H)
    (σ : H → W → Act m L δ) (h : O → H) (g : O → (Fin m → Circle) → ℝ) : O × (W × (Fin m × Bool → Bool) × Bool) → (Fin m → Circle) → ℝ := fun o t => g o.1 t * (life hY (hr t) b nx).p (h o.1) (σ (h o.1)) o.2

lemma onward_beliefs (hg : Beliefs g) (h : O → H) (σ : H → W → Act m L δ) : Beliefs (onward hY hr b nx σ h g) where
  cont o := (hg.cont o.1).mul (p_cont hY hr _ _ o.2)
  nn o t := mul_nonneg (hg.nn _ _) ((life hY (hr t) b nx).nn _ _ _)
  one := by
    rw [← hg.one, Fintype.sum_prod_type]
    refine sum_congr rfl fun o _ => ?_
    refine (integral_finsetSum (f := fun q t => g o t * (life hY (hr t) b nx).p (h o) (σ (h o)) q) _ fun q _ => fine ((hg.cont o).mul (p_cont hY hr (h o) (σ (h o)) q))).symm.trans ?_
    congr 1; funext t; rw [← mul_sum, (life hY (hr t) b nx).one, mul_one]

lemma toss_nonneg {k : Type*} [Fintype k] [DecidableEq k] {F : (k → Bool) → ℝ} (h : ∀ ε, 0 ≤ F ε) : 0 ≤ toss F := sum_nonneg fun ε _ => mul_nonneg (by positivity) (h ε)

/-- How far across a turn by `u` the places come to lie, squared. -/
noncomputable def lies (σ : ℕ → H → W → Act m L δ) (i : Fin m) (u : Circle) (t : Fin m → Circle) (n : ℕ) (h : H) : ℝ := lot fun w => toss fun ε => acr (dir t) (dir (turnBy i u * t)) i (lands δ (σ n h w).1 ε) ^ 2

lemma lies_cont (σ : ℕ → H → W → Act m L δ) (i u n h) : Continuous fun t => lies σ i u t n h := by
  have h1 := fun j => dir_cont (m := m) j
  have h2 := fun j => turned (dir_cont (m := m) j) (turnBy i u)
  unfold lies lot toss acr; fun_prop

/-- By how far the place is out at all, the way does not count. -/
lemma lies_le (hm : 0 < m) (σ : ℕ → H → W → Act m L δ) (i u t n h) : lies σ i u t n h ≤ (lot fun w => toss fun ε => ∑ s, lands δ (σ n h w).1 ε (i, s) ^ 2) * (‖(u : ℂ) - 1‖ ^ 2 / m) := by
  rw [mul_comm, ← lot_mul]
  refine lot_le fun w => ?_
  rw [← toss_mul]
  refine toss_le fun ε => ?_
  have h3 := sum_mul_sq_le_sq_mul_sq univ (fun s => lands δ (σ n h w).1 ε (i, s)) (fun s => dir t (i, s) - dir (turnBy i u * t) (i, s))
  rw [turn_len hm] at h3; exact h3.trans (le_of_eq (mul_comm _ _))

/-- **What an act tells is where it came to.** -/
theorem told (hg : Beliefs g) (h : O → H) (σ : ℕ → H → W → Act m L δ) (n i u) :
    common g i u - (∑ o, ∫ t, g o t * lies σ i u t n (h o) ∂even m) / (3 * Y ^ 2) ≤ common (onward hY hr b nx (σ n) h g) i u := by
  have ho := onward_beliefs (b := b) (nx := nx) hY hr hg h (σ n)
  rw [common, common, Fintype.sum_prod_type, sum_div, ← sum_sub_distrib]
  refine sum_le_sum fun o _ => ?_
  rw [← integral_finsetSum _ fun q _ => har_fine (ho.cont (o, q)) (ho.nn (o, q)) _, ← integral_div,
    ← integral_sub (f := fun t => har (g o t) (g o (turnBy i u * t))) (g := fun t => g o t * lies σ i u t n (h o) / (3 * Y ^ 2)) (har_fine (hg.cont o) (hg.nn o) _) ((fine ((hg.cont o).mul (lies_cont σ i u n (h o)))).div_const _)]
  refine integral_mono ((har_fine (hg.cont o) (hg.nn o) _).sub ((fine ((hg.cont o).mul (lies_cont σ i u n (h o)))).div_const _)) (integrable_finsetSum _ fun q _ => har_fine (ho.cont (o, q)) (ho.nn (o, q)) _) fun t => ?_
  have h1 := har_low (δ := δ) (b := b) (nx := nx) hY (hr t) (hr (turnBy i u * t)) (fun j hj => turn_off t i u hj) (h o) (σ n (h o)) (hg.nn o t) (hg.nn o (turnBy i u * t))
  have hl : 0 ≤ lies σ i u t n (h o) := lot_nonneg fun _ => toss_nonneg fun _ => sq_nonneg _
  have h2 := mul_le_mul_of_nonneg_right (har_first (hg.nn o t) (hg.nn o (turnBy i u * t))) (div_nonneg hl (by positivity) : 0 ≤ lies σ i u t n (h o) / (3 * Y ^ 2))
  change har (g o t) (g o (turnBy i u * t)) * (1 - lies σ i u t n (h o) / (3 * Y ^ 2)) ≤ ∑ q, har (onward hY hr b nx (σ n) h g (o, q) t) (onward hY hr b nx (σ n) h g (o, q) (turnBy i u * t)) at h1
  change har (g o t) (g o (turnBy i u * t)) - g o t * lies σ i u t n (h o) / (3 * Y ^ 2) ≤ _
  refine le_trans ?_ h1; rw [mul_div_assoc]; linarith

/-- An act on, seen from before it. -/
lemma pushes (hg : Beliefs g) (h : O → H) (σ : ℕ → H → W → Act m L δ) {e : (Fin m → Circle) → ℕ → H → ℝ} (he : ∀ n h, Continuous fun t => e t n h) (n) (R : Finset ℕ) (f : ℕ → ℕ) :
    ∑ o, ∫ t, onward hY hr b nx (σ n) h g o t * ∑ j ∈ R, mean (life hY (hr t) b nx) σ (e t) (f j) n (nx (h o.1) (σ n (h o.1)) o.2) ∂even m = ∑ o, ∫ t, g o t * ∑ j ∈ R, mean (life hY (hr t) b nx) σ (e t) (f j + 1) (n + 1) (h o) ∂even m := by
  have ho := onward_beliefs (b := b) (nx := nx) hY hr hg h (σ n)
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun o _ => ?_
  refine (integral_finsetSum (f := fun q t => onward hY hr b nx (σ n) h g (o, q) t * ∑ j ∈ R, mean (life hY (hr t) b nx) σ (e t) (f j) n (nx (h o) (σ n (h o)) q)) _ fun q _ => fine ((ho.cont (o, q)).mul (continuous_finsetSum _ fun j _ => life_cont hY hr σ he (f j) n _))).symm.trans ?_
  congr 1; funext t
  simp only [onward, mean, mul_sum, mul_assoc]; exact sum_comm

/-- **Later in a life, for any agent and whatever brought it to its places**: with `J` acts done and `N` to go, what is yet to be lost is no less than the equation at what the places come to so far have told. -/
theorem later (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (σ : ℕ → H → W → Act m L δ) (N i) {T : ℝ} (hT0 : 0 ≤ T) (hs : 1 / (m * D.t i ^ 2) ≤ s i) : ∀ J {O : Type} [Fintype O] {g : O → (Fin m → Circle) → ℝ}, Beliefs g → ∀ (h : O → H),
    (∀ u : Circle, 1 / 2 - T / (8 * Y ^ 2) * (‖(u : ℂ) - 1‖ ^ 2 / m) ≤ common g i u - (∑ o, ∫ t, g o t * ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lies σ i u t) j (N + J) (h o) ∂even m) / (3 * Y ^ 2)) →
    U D s δ Y i N (2 * m * Y ^ 2 + T) ≤ times (D.k i) * ∑ o, ∫ t, g o t * ∑ j ∈ range N, mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) (j + J) (N + J) (h o) ∂even m
  | 0, O, _, g, hg, h, hT => by
    have := circle_owes hY hr hb hm hg h σ N i hT0 (fun u => by simpa using hT u) hs
    simpa only [toll_mean, add_zero] using this
  | J + 1, O, _, g, hg, h, hT => by
    have h1 := later hb hm σ N i hT0 hs J (onward_beliefs (b := b) (nx := nx) hY hr hg h (σ (N + J))) (fun o => nx (h o.1) (σ (N + J) (h o.1)) o.2) fun u => by
      rw [pushes hY hr hg h σ (lies_cont σ i u) (N + J) (range J) fun j => j]
      have h2 := told (b := b) (nx := nx) hY hr hg h σ (N + J) i u
      have h3 := hT u
      have e : ∑ o, ∫ t, g o t * ∑ j ∈ range (J + 1), mean (life hY (hr t) b nx) σ (lies σ i u t) j (N + (J + 1)) (h o) ∂even m =
          ∑ o, ∫ t, g o t * ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lies σ i u t) (j + 1) (N + J + 1) (h o) ∂even m + ∑ o, ∫ t, g o t * lies σ i u t (N + J) (h o) ∂even m := by
        rw [← sum_add_distrib]; refine sum_congr rfl fun o _ => ?_
        refine Eq.trans ?_ (integral_add (f := fun t => g o t * ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lies σ i u t) (j + 1) (N + J + 1) (h o)) (g := fun t => g o t * lies σ i u t (N + J) (h o)) (fine ((hg.cont o).mul (continuous_finsetSum _ fun j _ => life_cont hY hr σ (lies_cont σ i u) _ _ _))) (fine ((hg.cont o).mul (lies_cont σ i u _ _))))
        congr 1; funext t; rw [← mul_add, sum_range_succ']; rfl
      rw [e, add_div] at h3; linarith
    rwa [pushes hY hr hg h σ (on_cont σ i) (N + J) (range N) fun j => j + J] at h1

/-- From the prior: `C` is how far out the places lay, squared and summed over the acts so far, in the mean. -/
theorem later_even (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (σ : ℕ → H → W → Act m L δ) (N J i) (hs : 1 / (m * D.t i ^ 2) ≤ s i) (h : H) {C : ℝ}
    (hC : ∫ t, ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (fun n h => lot fun w => toss fun ε => ∑ s, lands δ (σ n h w).1 ε (i, s) ^ 2) j (N + J) h ∂even m ≤ C) :
    U D s δ Y i N (2 * m * Y ^ 2 + 8 / 3 * C) ≤ times (D.k i) * ∫ t, ∑ j ∈ range N, mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) (j + J) (N + J) h ∂even m := by
  set e : ℕ → H → ℝ := fun n h => lot fun w => toss fun ε => ∑ s, lands δ (σ n h w).1 ε (i, s) ^ 2 with he
  have e0 : ∀ n h, 0 ≤ e n h := fun n h => lot_nonneg fun _ => toss_nonneg fun _ => sum_nonneg fun _ _ => sq_nonneg _
  have C0 : 0 ≤ C := le_trans (integral_nonneg fun t => sum_nonneg fun j _ => mean_nn hY (hr t) σ e0 j _ _) hC
  have h1 := later hY hr hb hm σ N i (T := 8 / 3 * C) (by positivity) hs J even_beliefs (fun _ => h) fun u => by
    have h2 : ∀ (t) j n h, mean (life hY (hr t) b nx) σ (lies σ i u t) j n h ≤ mean (life hY (hr t) b nx) σ e j n h * (‖(u : ℂ) - 1‖ ^ 2 / m) := fun t j n h => by
      induction j generalizing n h with
      | zero => cases n with
        | zero => simp [mean]
        | succ n => exact lies_le hm σ i u t n h
      | succ j ih => cases n with
        | zero => simp [mean]
        | succ n => simp only [mean, sum_mul, mul_assoc]; exact sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih _ _) ((life hY (hr t) b nx).nn _ _ _)
    have h3 := integral_mono (μ := even m) (fine (continuous_finsetSum (range J) fun j _ => life_cont hY hr σ (lies_cont σ i u) j (N + J) h)) ((fine (continuous_finsetSum (range J) fun j _ => life_cont hY hr σ (e := fun _ => e) (fun _ _ => continuous_const) j (N + J) h)).mul_const (‖(u : ℂ) - 1‖ ^ 2 / m)) fun t => (sum_le_sum fun j _ => h2 t j _ _).trans (le_of_eq (sum_mul _ _ _).symm)
    rw [integral_mul_const] at h3
    have h4 := h3.trans (mul_le_mul_of_nonneg_right hC (by positivity))
    have h5 := div_le_div_of_nonneg_right h4 (by positivity : 0 ≤ 3 * Y ^ 2)
    have h6 := even_knows Y i u
    simp only [Fintype.univ_unit, sum_singleton, one_mul]
    have e1 : C * (‖(u : ℂ) - 1‖ ^ 2 / m) / (3 * Y ^ 2) = 8 / 3 * C / (8 * Y ^ 2) * (‖(u : ℂ) - 1‖ ^ 2 / m) := by field_simp
    rw [e1] at h5; simp only [zero_div, zero_mul, sub_zero] at h6; linarith
  simpa only [Fintype.univ_unit, sum_singleton, one_mul] using h1

/-! What the agent loses from any record. -/

/-- **From any beliefs the agent loses no more than five halves of it**, if the mean on its record is out by no more than its coverage says, `5 / 2 · Y² / P` squared. No belief that knows so little (`Knows`) can hold a mean much nearer (van Trees, by hand). -/
theorem near_later (hm : 0 < m) (hg : Beliefs g) (hR : Room D L s δ) (N) (P : Fin m → ℝ) (hP : ∀ i, 0 < P i) (r : O → Rec m L) (cov : ∀ o i, (r o).2.1 i = P i)
    (out : ∀ i, ∑ o, ∫ t, g o t * OnePrice.miss (dir t) i (r o) ∂even m ≤ 5 / 2 * Y ^ 2 * P i) :
    ∑ o, ∫ t, g o t * (D.tells δ (dir t) N (r o).1.1 - earn (life hY (hr t) Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) N (r o)) ∂even m ≤ 5 / 2 * ∑ i, U D s δ Y i N (P i) := by
  have cl : ∀ i o, Continuous fun t => g o t * toll (life hY (hr t) Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) (lackOn D Prod.fst (near Y hR) i (dir t)) N (r o) := fun i o => by
    simp only [toll_mean]; exact (hg.cont o).mul (continuous_finsetSum _ fun j _ => life_cont hY hr _ (on_cont _ i) j N (r o))
  have cs : ∀ i o, Continuous fun t : Fin m → Circle => g o t * OnePrice.miss (dir t) i (r o) := fun i o => by
    have h1 := fun s => dir_cont (m := m) (i, s)
    refine (hg.cont o).mul ?_; unfold OnePrice.miss; fun_prop
  have e : ∀ o t, D.tells δ (dir t) N (r o).1.1 - earn (life hY (hr t) Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) N (r o) = ∑ i, toll (life hY (hr t) Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) (lackOn D Prod.fst (near Y hR) i (dir t)) N (r o) :=
    fun o t => lacks_on (b := Prod.fst) hY (hr t) (fun _ _ _ => rfl) (near Y hR) N (r o)
  have e2 : ∑ o, ∫ t, g o t * (D.tells δ (dir t) N (r o).1.1 - earn (life hY (hr t) Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) N (r o)) ∂even m = ∑ i, ∑ o, ∫ t, g o t * toll (life hY (hr t) Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) (lackOn D Prod.fst (near Y hR) i (dir t)) N (r o) ∂even m := by
    rw [sum_comm]; refine sum_congr rfl fun o _ => ?_
    simp only [e, mul_sum]; exact integral_finsetSum _ fun i _ => fine (cl i o)
  rw [e2, mul_sum]
  refine sum_le_sum fun i _ => ?_
  set y := yet (D.cares i) (fun _ => δ i ^ 2) (pick D s δ Y i) N (P i) with hy
  have y0 : 0 ≤ y := yet_nonneg (D.cares_nonneg i) _ _ _
  set A := 5 / 2 * U D s δ Y i N (P i) - y * (5 / 2 * Y ^ 2 * P i) with hA
  have h1 : ∀ o, ∫ t, g o t * toll (life hY (hr t) Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) (lackOn D Prod.fst (near Y hR) i (dir t)) N (r o) ∂even m ≤ A * ∫ t, g o t ∂even m + y * ∫ t, g o t * OnePrice.miss (dir t) i (r o) ∂even m := fun o => by
    rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((fine (hg.cont o)).const_mul _) ((fine (cs i o)).const_mul _)]
    refine integral_mono (fine (cl i o)) (((fine (hg.cont o)).const_mul _).add ((fine (cs i o)).const_mul _)) fun t => ?_
    have h2 := near_circle hR hY (hr t) (dir_abs hm t) (fun y ε => by
      have h := abs_le.1 (part hr t (r o).1 y ε)
      have := sq_le_sq' h.1 h.2; linarith) i N (r o) (by rw [cov]; exact hP i)
    rw [cov, ← hy] at h2
    refine (mul_le_mul_of_nonneg_left h2 (hg.nn o t)).trans (le_of_eq ?_)
    rw [hA]; ring
  refine (sum_le_sum fun o _ => h1 o).trans ?_
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, hg.one, mul_one]
  have h2 := mul_le_mul_of_nonneg_left (out i) y0
  rw [hA]; linarith

/-- **So from any such beliefs what is best to be had comes down to one equation over acts left and coverage, both ways**, in the mean over them and for any agent beside it. `c` is how much more they know than the record they hand over. -/
theorem both (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (hg : Beliefs g) (h : O → H) (σ : ℕ → H → W → Act m L δ) (hR : Room D L s δ) (N) {T : Fin m → ℝ} (hT0 : ∀ i, 0 ≤ T i) (hT : ∀ i, Knows Y g i (T i)) (hs : ∀ i, 1 / (m * D.t i ^ 2) ≤ s i) {K : ℝ} (hK : ∀ i, D.k i ≤ K)
    {P : Fin m → ℝ} (hP : ∀ i, 0 < P i) {c : ℝ} (hc : 1 ≤ c) (hc' : ∀ i, 2 * m * Y ^ 2 + T i ≤ c * P i) (S : O → Fin m × Bool → ℝ) (out : ∀ i, ∑ o, ∫ t, g o t * OnePrice.miss (dir t) i ((b (h o), P, S o) : Rec m L) ∂even m ≤ 5 / 2 * Y ^ 2 * P i) :
    ∑ o, ∫ t, g o t * (D.tells δ (dir t) N (b (h o)).1 - earn (life hY (hr t) Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) N (b (h o), P, S o)) ∂even m ≤
      5 / 2 * c * times K * ∑ o, ∫ t, g o t * (D.tells δ (dir t) N (b (h o)).1 - earn (life hY (hr t) b nx) σ N (h o)) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have h1 := near_later hY hr hm hg hR N P hP (fun o => (b (h o), P, S o)) (fun _ _ => rfl) out
  have h2 := floor hY hr hb hm hg h σ N hT0 hT hs hK
  have h3 : ∑ i, U D s δ Y i N (P i) ≤ c * ∑ i, U D s δ Y i N (2 * m * Y ^ 2 + T i) := by
    rw [mul_sum]
    refine sum_le_sum fun i _ => (owe_wide (D.toil_nonneg i) (D.cares_nonneg i) (sq_nonneg Y) (fun _ => sq_nonneg _) (hR i).1.2 hc N (hP i)).trans (mul_le_mul_of_nonneg_left ?_ (by linarith))
    exact owe_anti (D.toil_nonneg i) (D.cares_nonneg i) (sq_nonneg Y) (fun _ => sq_nonneg _) (hR i).1.2 N (add_pos_of_pos_of_nonneg (by positivity) (hT0 i)) (hc' i)
  have h4 := mul_le_mul_of_nonneg_left (h3.trans (mul_le_mul_of_nonneg_left h2 (by linarith))) (by norm_num : (0 : ℝ) ≤ 5 / 2)
  linarith

/-- **From the start the agent loses no more than five halves of it in every world.** -/
theorem near_loss (hm : 0 < m) (hR : Room D L s δ) (t : Fin m → Circle) (N) (x : Box (Fin m × Bool) L) :
    D.tells δ (dir t) N x.1 - earn (life hY (hr t) Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) N (x, fun _ => 2 * m * Y ^ 2, 0) ≤ 5 / 2 * ∑ i, U D s δ Y i N (2 * m * Y ^ 2) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  rw [show x.1 = (Prod.fst ((x, fun _ => 2 * m * Y ^ 2, 0) : Rec m L)).1 from rfl, lacks_on hY (hr t) (fun _ _ _ => rfl), mul_sum]
  refine sum_le_sum fun i _ => ?_
  have h1 := near_circle hR hY (hr t) (dir_abs hm t) (fun y ε => by
    have h := abs_le.1 (part hr t x y ε)
    have := sq_le_sq' h.1 h.2; linarith) i N (x, fun _ => 2 * m * Y ^ 2, 0) (by change 0 < 2 * m * Y ^ 2; positivity)
  have h2 : OnePrice.miss (dir t) i ((x, fun _ => 2 * m * Y ^ 2, 0) : Rec m L) - 5 / 2 * Y ^ 2 * (2 * m * Y ^ 2) ≤ 0 := by
    have h3 := dir_on hm t i
    have e : OnePrice.miss (dir t) i ((x, fun _ => 2 * m * Y ^ 2, 0) : Rec m L) = (2 * m * Y ^ 2) ^ 2 * (dir t (i, true) ^ 2 + dir t (i, false) ^ 2) := by
      simp only [OnePrice.miss, Pi.zero_apply, Fintype.sum_bool]; ring
    rw [e, h3, show (2 * m * Y ^ 2) ^ 2 * (1 / m) = 4 * (m * (Y ^ 2) ^ 2) by field_simp; ring]
    have : 0 ≤ m * (Y ^ 2) ^ 2 := by positivity
    linarith
  have h4 := mul_nonpos_of_nonneg_of_nonpos (yet_nonneg (f := fun _ => δ i ^ 2) (D.cares_nonneg i) (pick D s δ Y i) N (2 * m * Y ^ 2)) h2
  change toll _ _ _ N _ ≤ 5 / 2 * U D s δ Y i N (2 * m * Y ^ 2) + yet (D.cares i) (fun _ => δ i ^ 2) (pick D s δ Y i) N (2 * m * Y ^ 2) * (OnePrice.miss (dir t) i ((x, fun _ => 2 * m * Y ^ 2, 0) : Rec m L) - 5 / 2 * Y ^ 2 * (2 * m * Y ^ 2)) at h1
  linarith

/-- **One rule near Bayes for every kick, none too, and every length of life**: in each world, against any agent's mean. -/
theorem ratio (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (hR : Room D L s δ) (hs : ∀ i, 1 / (m * D.t i ^ 2) ≤ s i) {K : ℝ} (hK : ∀ i, D.k i ≤ K) (σ : ℕ → H → W → Act m L δ) (N) (h : H) (t : Fin m → Circle) :
    D.tells δ (dir t) N (b h).1 - earn (life hY (hr t) Prod.fst (jot D (fun i => (hR i).1.1) Y)) (near Y hR) N (b h, fun _ => 2 * m * Y ^ 2, 0) ≤
      5 / 2 * times K * ∫ t, (D.tells δ (dir t) N (b h).1 - earn (life hY (hr t) b nx) σ N h) ∂even m := by
  have h1 := near_loss hY hr hm hR t N (b h)
  have h2 := floor hY hr hb hm even_beliefs (fun _ => h) σ N (T := 0) (fun _ => le_rfl) (even_knows Y) hs hK
  simp only [Fintype.univ_unit, sum_singleton, one_mul, Pi.zero_apply, add_zero] at h2
  have h3 := mul_le_mul_of_nonneg_left h2 (by norm_num : (0 : ℝ) ≤ 5 / 2)
  linarith

/-- The bound on the pay can be had. -/
lemma fits (hm : 0 < m) (hδ : ∀ i, 0 ≤ δ i) (hY : 1 + 2 * ∑ j : Fin m × Bool, L ^ 2 * (1 + D.q j.1 + 4 * D.ρ j.1) ≤ Y) (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Act m L δ) (ε) : |D.pays (dir t) x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2 := by
  have h1 : ∀ j, |lands δ y.1 ε j * dir t j - D.q j.1 / 2 * lands δ y.1 ε j ^ 2 - D.ρ j.1 / 2 * (y.1 j - D.a j.1 * x.1 j) ^ 2| ≤ dir t j ^ 2 / 2 + L ^ 2 * (1 + D.q j.1 + 4 * D.ρ j.1) := fun j => by
    obtain ⟨z1, z2⟩ := abs_le.1 (lands_in hδ y ε j)
    obtain ⟨y1, y2⟩ := abs_le.1 (y.2 j)
    have h0 := hδ j.1; have hq := (D.hq j.1).le; have hρ := D.hρ j.1
    have hL : 0 ≤ L := (abs_nonneg _).trans (x.2 j)
    have hx : |D.a j.1 * x.1 j| ≤ L := by rw [abs_mul]; exact (mul_le_mul (D.calm j.1) (x.2 j) (abs_nonneg _) zero_le_one).trans (one_mul L).le
    obtain ⟨x1, x2⟩ := abs_le.1 hx
    have hz := sq_le_sq' z1 z2
    have a1 := mul_le_mul_of_nonneg_left hz (by positivity : 0 ≤ D.q j.1 / 2)
    have a2 := mul_le_mul_of_nonneg_left (sq_le_sq' (by linarith : -(2 * L) ≤ y.1 j - D.a j.1 * x.1 j) (by linarith)) (by positivity : 0 ≤ D.ρ j.1 / 2)
    have a3 : 0 ≤ D.ρ j.1 / 2 * (y.1 j - D.a j.1 * x.1 j) ^ 2 := by positivity
    have a4 : 0 ≤ D.q j.1 / 2 * lands δ y.1 ε j ^ 2 := by positivity
    have a5 := mul_nonneg (sq_nonneg L) hq; have a6 := mul_nonneg (sq_nonneg L) hρ
    exact abs_le.2 ⟨by nlinarith [sq_nonneg (lands δ y.1 ε j + dir t j)], by nlinarith [sq_nonneg (lands δ y.1 ε j - dir t j), sq_nonneg L]⟩
  have h2 := (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j (_ : j ∈ univ) => h1 j)
  rw [sum_add_distrib, ← sum_div, sum_dir hm] at h2
  unfold Law.pays; linarith
end Prior

/-! ### What the one objective comes to -/

section One
variable {m : ℕ} {D : Law m} {L Y : ℝ} {s δ : Fin m → ℝ}

/-- **The objective**: the pay of an act and what may be had after it, both as if the mean were true, less what will be lost for want of knowing, circle by circle, at the coverage the act leaves in each of its two directions. -/
noncomputable def worth (D : Law m) (s : Fin m → ℝ) (Y : ℝ) (n : ℕ) (h : Rec m L) (a : (Fin m × Bool → Bool) → Act m L δ) : ℝ :=
  (lot fun w => toss fun ε => D.pays (believes h) h.1.1 (a w).1 (lands δ (a w).1 ε) + D.tells δ (believes h) n (lands δ (a w).1 ε)) -
    ∑ i, pair (D.toil i) (D.cares i) (Y ^ 2) (fun _ => δ i ^ 2) (s i) n (h.2.1 i + (lot fun w => stray a w (i, true) ^ 2) + δ i ^ 2) (h.2.1 i + (lot fun w => stray a w (i, false) ^ 2) + δ i ^ 2)

/-- **`near` does best by it**, of all acts that stray no farther than there is room for. What is best by the mean, how far to stray, and to stray alike in both directions of a circle all come out of it. -/
theorem one_objective (hR : Room D L s δ) (n) (h : Rec m L) (hP : ∀ i, 0 < h.2.1 i) (a : (Fin m × Bool → Bool) → Act m L δ)
    (short : ∀ i, (lot fun w => stray a w (i, true) ^ 2) + (lot fun w => stray a w (i, false) ^ 2) ≤ 2 * s i) :
    worth D s Y n h a ≤ worth D s Y n h (near Y hR n h) := by
  set g := believes h with hg
  set u := D.best n h.1.1 g with hu
  have val : ∀ a : (Fin m × Bool → Bool) → Act m L δ, worth D s Y n h a = D.tells δ g (n + 1) h.1.1 - (∑ i, (D.toil i n * ((lot fun w => stray a w (i, true) ^ 2) + (lot fun w => stray a w (i, false) ^ 2)) +
      pair (D.toil i) (D.cares i) (Y ^ 2) (fun _ => δ i ^ 2) (s i) n (h.2.1 i + (lot fun w => stray a w (i, true) ^ 2) + δ i ^ 2) (h.2.1 i + (lot fun w => stray a w (i, false) ^ 2) + δ i ^ 2)) + ∑ j, D.toil j.1 n * ((lot fun w => (a w).1 j) - u j) ^ 2) := fun a => by
    have split : ∀ j, (lot fun w => ((a w).1 j - u j) ^ 2) = (lot fun w => stray a w j ^ 2) + ((lot fun w => (a w).1 j) - u j) ^ 2 := fun j => by
      set k := lot fun w => (a w).1 j with hk
      have : ∀ w, ((a w).1 j - u j) ^ 2 = stray a w j ^ 2 + (2 * (k - u j) * (a w).1 j + ((k - u j) ^ 2 - 2 * (k - u j) * k)) := fun w => by rw [stray, ← hk]; ring
      simp only [this]
      rw [lot_add, lot_add, lot_mul, lot_const, ← hk]; ring
    rw [worth]
    simp only [D.lack]
    have : ∀ w, D.tells δ (believes h) (n + 1) h.1.1 - ∑ j, D.toil j.1 n * ((a w).1 j - D.best n h.1.1 (believes h) j) ^ 2 = D.tells δ (believes h) (n + 1) h.1.1 + -1 * ∑ j, D.toil j.1 n * ((a w).1 j - D.best n h.1.1 (believes h) j) ^ 2 := fun w => by ring
    simp only [this]
    rw [lot_add, lot_const, lot_mul, lot_sum]
    simp only [lot_mul, ← hg, ← hu, split, mul_add, sum_add_distrib, Fintype.sum_prod_type, Fintype.sum_bool]; ring
  have e0 : ∀ i s', (lot fun w => stray (near Y hR n h) w (i, s') ^ 2) = pick D s δ Y i n (h.2.1 i) := fun i s' => by
    simp only [near_stray, mul_pow, Real.sq_sqrt (pick_in (fun i => (hR i).1.2) i n (h.2.1 i)).1]
    have : ∀ w : Fin m × Bool → Bool, sgn (w (i, s')) ^ 2 = 1 := fun w => by rw [sq, sgn_sq]
    simp only [this, mul_one, lot_const]
  have e1 : ∀ j, (lot fun w => (near Y hR n h w).1 j) = u j := fun j => by
    simp only [near]; rw [lot_toss, toss_add, toss_const, toss_mul, toss_sgn]; simp [hu, hg]
  rw [val, val]
  simp only [e0, e1, sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, sum_const_zero, add_zero]
  have h3 : 0 ≤ ∑ j, D.toil j.1 n * ((lot fun w => (a w).1 j) - u j) ^ 2 := sum_nonneg fun j _ => mul_nonneg (D.toil_nonneg _ _) (sq_nonneg _)
  refine sub_le_sub_left (le_trans (sum_le_sum fun i _ => ?_) (le_add_of_nonneg_right h3)) _
  set b1 := lot fun w => stray a w (i, true) ^ 2 with hb1
  set b2 := lot fun w => stray a w (i, false) ^ 2 with hb2
  have h1 : 0 ≤ b1 := lot_nonneg fun _ => sq_nonneg _
  have h2 : 0 ≤ b2 := lot_nonneg fun _ => sq_nonneg _
  have hs := (hR i).1.2; have hp := pick_in (D := D) (δ := δ) (Y := Y) (fun i => (hR i).1.2) i n (h.2.1 i)
  have hd := sq_nonneg (δ i)
  have a1 := pair_le (D.toil_nonneg i) (D.cares_nonneg i) (sq_nonneg Y) (fun _ => hd) hs n (P := h.2.1 i + pick D s δ Y i n (h.2.1 i) + δ i ^ 2) (by linarith [hP i])
  have a2 := pair_ge (D.toil_nonneg i) (D.cares_nonneg i) (sq_nonneg Y) (fun _ => hd) hs n (P := h.2.1 i + b1 + δ i ^ 2) (P' := h.2.1 i + b2 + δ i ^ 2) (by linarith [hP i]) (by linarith [hP i])
  have a3 := (pick_best (δ := δ) (Y := Y) (D := D) (fun i => (hR i).1.2) i n (hP i)).1 ((b1 + b2) / 2) (by linarith) (by linarith [short i])
  rw [show (h.2.1 i + b1 + δ i ^ 2 + (h.2.1 i + b2 + δ i ^ 2)) / 2 = h.2.1 i + (b1 + b2) / 2 + δ i ^ 2 by ring] at a2
  simp only [U] at a3
  linarith

/-- **Certainty comes out of it** where the kicks cover enough by themselves, however long the life; and where few acts are left; and where enough is known. -/
theorem quiet (hs : ∀ i, 0 ≤ s i) (i) (n : ℕ) {P : ℝ} (hP : 0 < P) (h : D.k i ^ 2 * Y ^ 2 < D.t i ^ 2 * (P * δ i ^ 2) ∨ D.k i ^ 2 * (n * Y ^ 2) < D.t i ^ 2 * P ^ 2) : pick D s δ Y i n P = 0 := by
  have hD := sq_nonneg (δ i)
  have hr := sq_nonneg Y
  have hk := D.k_ge i; have ht := D.t_pos i
  have hk0 : 0 < D.k i := by linarith
  obtain ⟨V, V1, V2, -⟩ := D.cares_ok i
  refine no_stray (q := D.toil i) (w := D.cares i) (r := Y ^ 2) (f := fun _ => δ i ^ 2) (s := s i) (D.toil_nonneg i) (D.cares_nonneg i) hr (fun _ => hD) (hs i) hP ?_ (pick_in hs i n P).1 (pick_best hs i n hP).1
  have h0 : ∀ n {P : ℝ}, 0 < P → edge (D.cares i) (Y ^ 2) (fun _ => δ i ^ 2) n P ≤ D.k i ^ 2 / (2 * D.t i) * edge (fun _ => 1) (Y ^ 2) (fun _ => δ i ^ 2) n P := fun n => by
    induction n with
    | zero => intro P _; simp [edge]
    | succ n ih => intro P hP; rw [edge, edge, mul_add]; exact add_le_add (by rw [one_mul]; exact mul_le_mul_of_nonneg_right ((V1 n).trans V2) (by positivity)) (ih (by positivity))
  have h1 := h0 n (P := P + δ i ^ 2) (by positivity)
  refine lt_of_lt_of_le (lt_of_le_of_lt h1 ?_) (D.toil_ge i n)
  set e := edge (fun _ => 1) (Y ^ 2) (fun _ => δ i ^ 2) n (P + δ i ^ 2) with he
  suffices D.k i ^ 2 * e < D.t i ^ 2 by
    rw [div_mul_eq_mul_div, div_lt_iff₀ (by positivity)]; linarith
  rcases h with h | h
  · have hd : 0 < δ i ^ 2 := by
      by_contra h3
      have h4 : δ i ^ 2 = 0 := le_antisymm (not_lt.1 h3) hD
      rw [h4, mul_zero, mul_zero] at h; exact absurd h (not_lt.2 (by positivity))
    have h3 : δ i ^ 2 * e * P ≤ Y ^ 2 := (le_div_iff₀ hP).1 (edge_kicks hr hD n hP)
    have h4 := mul_le_mul_of_nonneg_left h3 (sq_nonneg (D.k i))
    refine lt_of_mul_lt_mul_right (a := P * δ i ^ 2) ?_ (by positivity)
    linarith
  · have h3 : e * P ^ 2 ≤ n * Y ^ 2 := (le_div_iff₀ (by positivity)).1 (edge_few hr hD n hP)
    have h4 := mul_le_mul_of_nonneg_left h3 (sq_nonneg (D.k i))
    refine lt_of_mul_lt_mul_right (a := P ^ 2) ?_ (by positivity)
    linarith

/-- From the start: a circle kicked by more than `k² / (2 m t²)` squared is never asked about, and none is in a life shorter than `(2 m t Y / k)²`. -/
theorem quiet_start (hm : 0 < m) (hY : 0 < Y) (hs : ∀ i, 0 ≤ s i) (i) (n : ℕ) {P : ℝ} (hP : 2 * m * Y ^ 2 ≤ P) (h : D.k i ^ 2 / (2 * m * D.t i ^ 2) < δ i ^ 2 ∨ D.k i ^ 2 * n < (2 * m * D.t i * Y) ^ 2) : pick D s δ Y i n P = 0 := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have ht := D.t_pos i
  have hY2 : 0 < Y ^ 2 := by positivity
  have h0 : 0 < 2 * m * Y ^ 2 := by positivity
  refine quiet hs i n (h0.trans_le hP) (h.imp (fun h => ?_) fun h => ?_)
  · rw [div_lt_iff₀ (by positivity)] at h
    calc _ < δ i ^ 2 * (2 * m * D.t i ^ 2) * Y ^ 2 := mul_lt_mul_of_pos_right h hY2
      _ = D.t i ^ 2 * (2 * m * Y ^ 2 * δ i ^ 2) := by ring
      _ ≤ _ := by gcongr
  · calc _ = D.k i ^ 2 * n * Y ^ 2 := by ring
      _ < (2 * m * D.t i * Y) ^ 2 * Y ^ 2 := mul_lt_mul_of_pos_right h hY2
      _ = D.t i ^ 2 * (2 * m * Y ^ 2) ^ 2 := by ring
      _ ≤ _ := by gcongr

/-- **What it comes to**, both sides, from any `P` that is worth the prior or more: `Y² / P`, and what is lost from where asking stops, `max P (min (Y √n / t) (Y² / (t δ)²))`; `OnePrice.run_log` has the sum. -/
theorem U_size (hm : 0 < m) (hY : 0 < Y) (i) (hs : 1 / (m * D.t i ^ 2) ≤ s i) {n : ℕ} (hn : 0 < n) {P : ℝ} (hP : 2 * m * Y ^ 2 ≤ P) :
    1 / (8 * D.k i ^ 2 * D.t i) * (Y ^ 2 / P + run (fun _ => 1) (D.t i ^ 2 * Y ^ 2) (fun _ => D.t i ^ 2 * δ i ^ 2) n (stop (D.t i ^ 2 * Y ^ 2) (D.t i ^ 2 * δ i ^ 2) n (D.t i ^ 2 * P))) ≤ U D s δ Y i n P ∧
    U D s δ Y i n P ≤ 11 * D.k i ^ 2 / (2 * D.t i) * (Y ^ 2 / P + run (fun _ => 1) (D.t i ^ 2 * Y ^ 2) (fun _ => D.t i ^ 2 * δ i ^ 2) n (stop (D.t i ^ 2 * Y ^ 2) (D.t i ^ 2 * δ i ^ 2) n (D.t i ^ 2 * P))) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hk := D.k_ge i; have ht := D.t_pos i
  have hk0 : 0 < D.k i := by linarith
  have hk2 : 1 ≤ D.k i ^ 2 := one_le_pow₀ hk
  have hP0 : 0 < P := lt_of_lt_of_le (by positivity) hP
  have hs0 : 0 < s i := lt_of_lt_of_le (by positivity) hs
  obtain ⟨V, V1, V2, V3⟩ := D.cares_ok i
  have V4 : 1 / (4 * D.k i ^ 2 * D.t i) ≤ V / (2 * D.k i ^ 2) := by
    have h1 : 1 / (2 * D.t i) ≤ V := by
      refine le_trans (le_of_eq ?_) (V1 0)
      simp [Law.cares, Law.lead, Law.stay, Law.t]
    rw [le_div_iff₀ (by positivity)]; refine le_trans (le_of_eq ?_) h1; field_simp; norm_num
  set R := run (fun _ => 1) (D.t i ^ 2 * Y ^ 2) (fun _ => D.t i ^ 2 * δ i ^ 2) n (stop (D.t i ^ 2 * Y ^ 2) (D.t i ^ 2 * δ i ^ 2) n (D.t i ^ 2 * P)) with hR
  have sz : ∀ w : ℝ, 1 / (4 * D.k i ^ 2) ≤ w → w ≤ D.k i ^ 2 → _ := fun w h1 h2 => size (q := fun n => D.toil i n / D.t i) (w := fun _ => w) (r := D.t i ^ 2 * Y ^ 2) (D := D.t i ^ 2 * δ i ^ 2) (s := D.t i ^ 2 * s i) (by positivity) (by positivity) (by positivity) (l := 1 / (4 * D.k i ^ 2)) (p := D.k i ^ 2) (by positivity)
    (fun n => by have h3 := div_le_div_of_nonneg_right (D.toil_ge i n) ht.le
                 have h4 : D.t i / 2 / D.t i = 1 / 2 := by field_simp
                 have h5 : 1 / (4 * D.k i ^ 2) ≤ 1 / 2 := one_div_le_one_div_of_le two_pos (by linarith)
                 linarith) (fun _ => h1) (fun n => ((div_le_one ht).2 (D.toil_le i n)).trans hk2) (fun _ => h2) monotone_const hn (P := D.t i ^ 2 * P) (by positivity)
  have e1 : D.t i ^ 2 * Y ^ 2 / (D.t i ^ 2 * P) = Y ^ 2 / P := by field_simp
  have R0 : 0 ≤ Y ^ 2 / P + R := by
    have h1 := (sz (D.k i ^ 2) ((div_le_one (by positivity)).2 (by linarith) |>.trans hk2) le_rfl)
    have h2 := h1.1.trans h1.2
    rw [e1, ← hR] at h2
    by_contra h3
    have h4 := not_le.1 h3
    have h5 : 0 ≤ Y ^ 2 / P / (D.t i ^ 2 * s i) := by positivity
    have h6 : 1 / (4 * D.k i ^ 2) / 2 ≤ D.k i ^ 2 * (4 + 3 * (Y ^ 2 / P / (D.t i ^ 2 * s i))) / 2 := by
      have : 1 / (4 * D.k i ^ 2) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
      nlinarith [mul_nonneg (sq_nonneg (D.k i)) h5]
    have h7 : 0 < D.k i ^ 2 * (4 + 3 * (Y ^ 2 / P / (D.t i ^ 2 * s i))) / 2 := by positivity
    nlinarith
  have hD : ∀ _ : ℕ, 0 ≤ δ i ^ 2 := fun _ => sq_nonneg _
  have sc : ∀ w : ℝ, owe (D.toil i) (fun _ => w / D.t i) (Y ^ 2) (fun _ => δ i ^ 2) (s i) n P = 1 / D.t i * owe (fun n => D.toil i n / D.t i) (fun _ => w) (D.t i ^ 2 * Y ^ 2) (fun _ => D.t i ^ 2 * δ i ^ 2) (D.t i ^ 2 * s i) n (D.t i ^ 2 * P) := fun w => by
    have := owe_scale (q := D.toil i) (w := fun _ => w / D.t i) (r := Y ^ 2) (f := fun _ => δ i ^ 2) (s := s i) ht n P
    rw [this]; congr 2; funext _; field_simp
  constructor
  · have h1 := owe_weigh (q := D.toil i) (w := fun _ => 1 / (4 * D.k i ^ 2) / D.t i) (w' := D.cares i) (r := Y ^ 2) (s := s i) (D.toil_nonneg i) (fun _ => by positivity) (sq_nonneg _) hD hs0.le (fun n => by
      have h2 := V3 n
      refine le_trans ?_ ((div_le_iff₀' (by positivity)).2 h2)
      rw [div_div]; exact V4) n hP0
    refine le_trans ?_ h1
    have h2 := mul_le_mul_of_nonneg_left (sz (1 / (4 * D.k i ^ 2)) le_rfl (((div_le_one (by positivity)).2 (by linarith)).trans hk2)).1 (by positivity : 0 ≤ 1 / D.t i)
    rw [sc]; refine le_trans (le_of_eq ?_) h2
    rw [e1, ← hR]; field_simp; ring
  · have h1 := owe_weigh (q := D.toil i) (w := D.cares i) (w' := fun _ => D.k i ^ 2 / 2 / D.t i) (r := Y ^ 2) (s := s i) (D.toil_nonneg i) (D.cares_nonneg i) (sq_nonneg _) hD hs0.le (fun n => by
      rw [div_div]; exact (V1 n).trans V2) n hP0
    refine h1.trans ?_
    have h2 := mul_le_mul_of_nonneg_left (sz (D.k i ^ 2 / 2) (by
      rw [div_le_div_iff₀ (by positivity) two_pos]; nlinarith) (by linarith)).2 (by positivity : 0 ≤ 1 / D.t i)
    rw [sc]; refine h2.trans ?_
    rw [e1, ← hR]
    have h3 : Y ^ 2 / P / (D.t i ^ 2 * s i) ≤ 1 / 2 := by
      have h4 : 1 / (m : ℝ) ≤ D.t i ^ 2 * s i := by
        have := mul_le_mul_of_nonneg_left hs (sq_nonneg (D.t i))
        refine le_trans (le_of_eq ?_) this; field_simp
      have h5 : Y ^ 2 / P ≤ 1 / (2 * m) := by rw [div_le_div_iff₀ hP0 (by positivity)]; linarith
      rw [div_le_iff₀ (by positivity)]
      refine h5.trans (le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left h4 (by norm_num : (0 : ℝ) ≤ 1 / 2))); field_simp
    have h4 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (by linarith : 4 + 3 * (Y ^ 2 / P / (D.t i ^ 2 * s i)) ≤ 11 / 2) (sq_nonneg (D.k i))) R0
    have h5 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ 1 / D.t i)
    refine h5.trans (le_of_eq ?_); field_simp
end One

/-! ### Any known moves -/

/-- **A body whose moves needn't turn together**: `x' = A x + B u + chance`, pay `x' · v - x'ᵀ Q x' / 2 - uᵀ R u / 2`. -/
structure Moves (k u : Type*) where
  A : Matrix k k ℝ
  B : Matrix k u ℝ
  Q : Matrix k k ℝ
  R : Matrix u u ℝ
  hQ : Qᵀ = Q
  hR : Rᵀ = R

namespace Moves
variable {k u : Type*} [Fintype k] [Fintype u] [DecidableEq k] [DecidableEq u] (D : Moves k u)

/-- Backward, with `n` acts to go (Riccati). -/
noncomputable def ric : ℕ → Matrix k k ℝ
  | 0 => 0
  | n + 1 => D.Aᵀ * (D.Q + ric n) * D.A - D.Aᵀ * (D.Q + ric n) * D.B * (D.R + D.Bᵀ * (D.Q + ric n) * D.B)⁻¹ * (D.Bᵀ * (D.Q + ric n) * D.A)

/-- What the square of a place costs, now and yet, -/
noncomputable def S (n : ℕ) : Matrix k k ℝ := D.Q + D.ric n
/-- what a stray costs, for halves of its square, -/
noncomputable def M (n : ℕ) : Matrix u u ℝ := D.R + D.Bᵀ * D.S n * D.B

/-- what a place along `v` pays yet, -/
noncomputable def lead : ℕ → Matrix k k ℝ
  | 0 => 0
  | n + 1 => D.Aᵀ * (1 + lead n) - D.Aᵀ * D.S n * D.B * (D.M n)⁻¹ * (D.Bᵀ * (1 + lead n))

/-- and what a wrong mean costs, for halves of its square. -/
noncomputable def C (n : ℕ) : Matrix k k ℝ := (D.Bᵀ * (1 + D.lead n))ᵀ * (D.M n)⁻¹ * (D.Bᵀ * (1 + D.lead n))

/-- The best act for who is told: linear in the place and in `v`. -/
noncomputable def best (n : ℕ) (x v : k → ℝ) : u → ℝ := (D.M n)⁻¹ *ᵥ (D.Bᵀ *ᵥ ((1 + D.lead n) *ᵥ v - D.S n *ᵥ (D.A *ᵥ x)))

/-- What an act pays. -/
noncomputable def pays (v : k → ℝ) (a : u → ℝ) (z : k → ℝ) : ℝ := z ⬝ᵥ v - z ⬝ᵥ D.Q *ᵥ z / 2 - a ⬝ᵥ D.R *ᵥ a / 2

/-- What who is told earns, `W` being the spread of the chance. -/
noncomputable def tells (W : Matrix k k ℝ) (v : k → ℝ) : ℕ → (k → ℝ) → ℝ := fun n x =>
  (∑ j ∈ range n, (v ⬝ᵥ D.C j *ᵥ v / 2 - (D.S j * W).trace / 2)) + x ⬝ᵥ D.lead n *ᵥ v - x ⬝ᵥ D.ric n *ᵥ x / 2

lemma ric_symm : ∀ n, (D.ric n)ᵀ = D.ric n
  | 0 => by simp [ric]
  | n + 1 => by
    have h := ric_symm n
    simp only [ric, transpose_sub, transpose_mul, transpose_add, transpose_transpose, transpose_nonsing_inv, h, D.hQ, D.hR, Matrix.mul_assoc]
lemma S_symm (n) : (D.S n)ᵀ = D.S n := by rw [S, transpose_add, D.hQ, ric_symm]
lemma M_symm (n) : (D.M n)ᵀ = D.M n := by simp only [M, transpose_add, transpose_mul, transpose_transpose, S_symm, D.hR, Matrix.mul_assoc]

/-- A symmetric form can be read from either side. -/
lemma swap {l : Type*} [Fintype l] {N : Matrix l l ℝ} (h : Nᵀ = N) (x y : l → ℝ) : x ⬝ᵥ N *ᵥ y = y ⬝ᵥ N *ᵥ x := by
  rw [dotProduct_mulVec, ← mulVec_transpose, h, dotProduct_comm]

/-- The square completed. -/
lemma square (n) (hM : IsUnit (D.M n).det) (x v : k → ℝ) (a : u → ℝ) :
    (D.A *ᵥ x + D.B *ᵥ a) ⬝ᵥ (1 + D.lead n) *ᵥ v - (D.A *ᵥ x + D.B *ᵥ a) ⬝ᵥ D.S n *ᵥ (D.A *ᵥ x + D.B *ᵥ a) / 2 - a ⬝ᵥ D.R *ᵥ a / 2 =
      v ⬝ᵥ D.C n *ᵥ v / 2 + x ⬝ᵥ D.lead (n + 1) *ᵥ v - x ⬝ᵥ D.ric (n + 1) *ᵥ x / 2 - (a - D.best n x v) ⬝ᵥ D.M n *ᵥ (a - D.best n x v) / 2 := by
  set E := 1 + D.lead n with hE
  set N := (D.M n)⁻¹ with hN
  have sN : Nᵀ = N := by rw [hN, transpose_nonsing_inv, M_symm]
  set y := D.A *ᵥ x with hy
  set g := D.Bᵀ *ᵥ (E *ᵥ v - D.S n *ᵥ y) with hg
  have hb : D.best n x v = N *ᵥ g := rfl
  have hMb : D.M n *ᵥ (N *ᵥ g) = g := by rw [mulVec_mulVec, hN, mul_nonsing_inv _ hM, one_mulVec]
  have adj : ∀ (w : u → ℝ) (z : k → ℝ), D.B *ᵥ w ⬝ᵥ z = w ⬝ᵥ D.Bᵀ *ᵥ z := fun w z => by rw [dotProduct_mulVec, vecMul_transpose]
  have adA : ∀ z : k → ℝ, x ⬝ᵥ D.Aᵀ *ᵥ z = y ⬝ᵥ z := fun z => by rw [dotProduct_mulVec, vecMul_transpose]
  have e1 : (a - D.best n x v) ⬝ᵥ D.M n *ᵥ (a - D.best n x v) = a ⬝ᵥ D.M n *ᵥ a - 2 * a ⬝ᵥ g + g ⬝ᵥ N *ᵥ g := by
    rw [hb, mulVec_sub, hMb, sub_dotProduct, dotProduct_sub, dotProduct_sub, swap (D.M_symm n) (N *ᵥ g) a, hMb, dotProduct_comm (N *ᵥ g) g]; ring
  have e2 : a ⬝ᵥ D.M n *ᵥ a = a ⬝ᵥ D.R *ᵥ a + D.B *ᵥ a ⬝ᵥ D.S n *ᵥ (D.B *ᵥ a) := by
    rw [M, add_mulVec, dotProduct_add, adj]; simp only [mulVec_mulVec, Matrix.mul_assoc]
  have e3 : a ⬝ᵥ g = D.B *ᵥ a ⬝ᵥ E *ᵥ v - D.B *ᵥ a ⬝ᵥ D.S n *ᵥ y := by rw [hg, ← adj, dotProduct_sub]
  have e4 : (y + D.B *ᵥ a) ⬝ᵥ D.S n *ᵥ (y + D.B *ᵥ a) = y ⬝ᵥ D.S n *ᵥ y + 2 * D.B *ᵥ a ⬝ᵥ D.S n *ᵥ y + D.B *ᵥ a ⬝ᵥ D.S n *ᵥ (D.B *ᵥ a) := by
    rw [mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, swap (D.S_symm n) y (D.B *ᵥ a)]; ring
  set p := D.Bᵀ *ᵥ (E *ᵥ v) with hp
  set q := D.Bᵀ *ᵥ (D.S n *ᵥ y) with hq
  have e5 : g ⬝ᵥ N *ᵥ g = p ⬝ᵥ N *ᵥ p - 2 * q ⬝ᵥ N *ᵥ p + q ⬝ᵥ N *ᵥ q := by
    have : g = p - q := by rw [hg, mulVec_sub]
    rw [this, mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, swap sN p q]; ring
  have e6 : v ⬝ᵥ D.C n *ᵥ v = p ⬝ᵥ N *ᵥ p := by
    rw [C, ← hE, ← hN, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec v, vecMul_transpose, hp]; simp only [mulVec_mulVec]
  have qa : ∀ z : u → ℝ, x ⬝ᵥ (D.Aᵀ * D.S n * D.B) *ᵥ z = q ⬝ᵥ z := fun z => by
    rw [Matrix.mul_assoc, ← mulVec_mulVec, adA, ← mulVec_mulVec, swap (D.S_symm n) y, adj, dotProduct_comm]
  have e7 : x ⬝ᵥ D.lead (n + 1) *ᵥ v = y ⬝ᵥ E *ᵥ v - q ⬝ᵥ N *ᵥ p := by
    rw [lead, ← hE, ← hN, sub_mulVec, dotProduct_sub, ← mulVec_mulVec, adA, Matrix.mul_assoc _ N, ← mulVec_mulVec, qa, hp]; simp only [mulVec_mulVec]
  have e8 : x ⬝ᵥ D.ric (n + 1) *ᵥ x = y ⬝ᵥ D.S n *ᵥ y - q ⬝ᵥ N *ᵥ q := by
    have : D.ric (n + 1) = D.Aᵀ * (D.S n * D.A) - D.Aᵀ * D.S n * D.B * (N * (D.Bᵀ * (D.S n * D.A))) := by rw [ric, hN]; simp only [M, S, Matrix.mul_assoc]
    rw [this, sub_mulVec, dotProduct_sub, ← mulVec_mulVec, adA, ← mulVec_mulVec, ← mulVec_mulVec x (D.Aᵀ * D.S n * D.B), qa, hq]; simp only [hy, mulVec_mulVec]
  rw [e1, e2, e3, e4, e5, e6, e7, e8, add_dotProduct]; ring

/-- **A life of that body**, any record and any chance: only its mean, its spread `W` and the mean pay are asked for. -/
structure Walks {H O : Type*} [Fintype O] (L : Life H (u → ℝ) O) (b : H → k → ℝ) (W : Matrix k k ℝ) (v : k → ℝ) : Prop where
  mean : ∀ h a j, ∑ o, L.p h a o * b (L.next h a o) j = (D.A *ᵥ b h + D.B *ᵥ a) j
  spread : ∀ h a i j, ∑ o, L.p h a o * ((b (L.next h a o) i - (D.A *ᵥ b h + D.B *ᵥ a) i) * (b (L.next h a o) j - (D.A *ᵥ b h + D.B *ᵥ a) j)) = W i j
  pay : ∀ h a, ∑ o, L.p h a o * L.pay h a o = ∑ o, L.p h a o * D.pays v a (b (L.next h a o))

variable {D} {H O : Type*} [Fintype O] {L : Life H (u → ℝ) O} {b : H → k → ℝ} {W : Matrix k k ℝ} {v : k → ℝ}

lemma Walks.lin (w : D.Walks L b W v) (h a) (c : k → ℝ) : ∑ o, L.p h a o * (b (L.next h a o) ⬝ᵥ c) = (D.A *ᵥ b h + D.B *ᵥ a) ⬝ᵥ c := by
  simp only [dotProduct, mul_sum]; rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [← w.mean h a j, sum_mul]; exact sum_congr rfl fun o _ => by ring

lemma Walks.quad (w : D.Walks L b W v) (h a) (N : Matrix k k ℝ) : ∑ o, L.p h a o * (b (L.next h a o) ⬝ᵥ N *ᵥ b (L.next h a o)) = (D.A *ᵥ b h + D.B *ᵥ a) ⬝ᵥ N *ᵥ (D.A *ᵥ b h + D.B *ᵥ a) + (N * W).trace := by
  set z := D.A *ᵥ b h + D.B *ᵥ a with hz
  have e : ∀ i j, ∑ o, L.p h a o * (b (L.next h a o) i * b (L.next h a o) j) = z i * z j + W i j := fun i j => by
    have h1 := w.spread h a i j; have h2 := w.mean h a i; have h3 := w.mean h a j; have h4 := L.one h a
    rw [← hz] at h1 h2 h3
    have : ∀ o, L.p h a o * (b (L.next h a o) i * b (L.next h a o) j) = L.p h a o * ((b (L.next h a o) i - z i) * (b (L.next h a o) j - z j)) + z j * (L.p h a o * b (L.next h a o) i) + z i * (L.p h a o * b (L.next h a o) j) - z i * z j * L.p h a o := fun o => by ring
    simp only [this, sum_add_distrib, sum_sub_distrib, ← mul_sum]; rw [h1, h2, h3, h4]; ring
  have e2 : ∀ x y : k → ℝ, x ⬝ᵥ N *ᵥ y = ∑ i, ∑ j, N i j * (x i * y j) := fun x y => by
    simp only [dotProduct, mulVec, mul_sum]; exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  simp only [e2, mul_sum]
  rw [sum_comm]
  have e3 : (N * W).trace = ∑ i, ∑ j, N i j * W i j := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply]
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    have h1 := w.spread h a i j; have h2 := w.spread h a j i
    have h3 : W j i = W i j := by rw [← h1, ← h2]; exact sum_congr rfl fun o _ => by ring
    simp only [h3]
  rw [e3, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rw [← mul_add, ← e i j, mul_sum]; exact sum_congr rfl fun o _ => by ring

/-- **The loss for any known moves**: exactly a sum of squares of strays from the best act for who is told, weighed by matrices known beforehand. Any agent, any record; what the act may look like is free. -/
theorem lacks_any (hM : ∀ n, IsUnit (D.M n).det) (w : D.Walks L b W v) (σ : ℕ → H → u → ℝ) : ∀ n h, D.tells W v n (b h) - earn L σ n h =
    toll L σ (fun n h => (σ n h - D.best n (b h) v) ⬝ᵥ D.M n *ᵥ (σ n h - D.best n (b h) v) / 2) n h
  | 0, h => by simp [tells, earn, toll, lead, ric]
  | n + 1, h => by
    set a := σ n h with ha
    set z := D.A *ᵥ b h + D.B *ᵥ a with hz
    set c := ∑ j ∈ range n, (v ⬝ᵥ D.C j *ᵥ v / 2 - (D.S j * W).trace / 2) with hc
    have h1 : ∑ o, L.p h a o * (D.pays v a (b (L.next h a o)) + D.tells W v n (b (L.next h a o))) = z ⬝ᵥ (1 + D.lead n) *ᵥ v - z ⬝ᵥ D.S n *ᵥ z / 2 - (D.S n * W).trace / 2 - a ⬝ᵥ D.R *ᵥ a / 2 + c := by
      have e : ∀ o, L.p h a o * (D.pays v a (b (L.next h a o)) + D.tells W v n (b (L.next h a o))) = L.p h a o * (b (L.next h a o) ⬝ᵥ (1 + D.lead n) *ᵥ v) - 1 / 2 * (L.p h a o * (b (L.next h a o) ⬝ᵥ D.S n *ᵥ b (L.next h a o))) + (c - a ⬝ᵥ D.R *ᵥ a / 2) * L.p h a o := fun o => by
        rw [pays, tells, ← hc, S, add_mulVec, add_mulVec, one_mulVec, dotProduct_add, dotProduct_add]; ring
      simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum]
      rw [w.lin, w.quad, L.one, ← hz]; ring
    have h2 := D.square n (hM n) (b h) v a
    rw [← hz] at h2
    have h3 : D.tells W v (n + 1) (b h) = c + v ⬝ᵥ D.C n *ᵥ v / 2 - (D.S n * W).trace / 2 + b h ⬝ᵥ D.lead (n + 1) *ᵥ v - b h ⬝ᵥ D.ric (n + 1) *ᵥ b h / 2 := by rw [tells, sum_range_succ, ← hc]; ring
    have h4 : ∑ o, L.p h a o * toll L σ (fun n h => (σ n h - D.best n (b h) v) ⬝ᵥ D.M n *ᵥ (σ n h - D.best n (b h) v) / 2) n (L.next h a o) = ∑ o, L.p h a o * D.tells W v n (b (L.next h a o)) - ∑ o, L.p h a o * earn L σ n (L.next h a o) := by
      rw [← sum_sub_distrib]; exact sum_congr rfl fun o _ => by rw [← lacks_any hM w σ n, mul_sub]
    rw [toll, earn, ← ha, h4]
    simp only [mul_add, sum_add_distrib] at h1 ⊢
    have h5 := w.pay h a
    linarith

/-- **What certainty loses in an act is a square in what its mean has wrong**, the place gone from it. -/
theorem certainty (hM : ∀ n, IsUnit (D.M n).det) (n) (x g v : k → ℝ) : (D.best n x g - D.best n x v) ⬝ᵥ D.M n *ᵥ (D.best n x g - D.best n x v) = (g - v) ⬝ᵥ D.C n *ᵥ (g - v) := by
  set N := (D.M n)⁻¹ with hN
  set p := D.Bᵀ *ᵥ ((1 + D.lead n) *ᵥ (g - v)) with hp
  have h1 : D.best n x g - D.best n x v = N *ᵥ p := by
    rw [best, best, ← hN, ← mulVec_sub, ← mulVec_sub, hp, mulVec_sub (1 + D.lead n)]; congr 2; abel
  rw [h1, mulVec_mulVec _ (D.M n), hN, mul_nonsing_inv _ (hM n), one_mulVec, ← hN, C, ← hN, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec (g - v), vecMul_transpose, dotProduct_comm, hp, mulVec_mulVec (g - v)]

/-- Where the best act leads: what it leaves of the place, and what of `v` it brings in. -/
noncomputable def left (D : Moves k u) (n : ℕ) : Matrix k k ℝ := D.A - D.B * (D.M n)⁻¹ * (D.Bᵀ * D.S n * D.A)

lemma goes (n) (x v : k → ℝ) : D.A *ᵥ x + D.B *ᵥ D.best n x v = D.left n *ᵥ x + (D.B * (D.M n)⁻¹ * (D.Bᵀ * (1 + D.lead n))) *ᵥ v := by
  simp only [best, left, sub_mulVec, mulVec_sub, mulVec_mulVec, Matrix.mul_assoc]; abel

/-- **What chance brings lives on through the loop closed, not through `A`**: if acts cost nothing and reach everywhere, nothing of it is left an act on, whatever `A` is. -/
theorem undone (D : Moves k k) (hR : D.R = 0) (hB : IsUnit D.B.det) (n) (hS : IsUnit (D.S n).det) : D.left n = 0 := by
  have hBt : IsUnit D.Bᵀ.det := by rwa [det_transpose]
  have e : D.M n = D.Bᵀ * D.S n * D.B := by rw [M, hR, zero_add]
  have h : D.B * (D.B⁻¹ * ((D.S n)⁻¹ * D.Bᵀ⁻¹)) * (D.Bᵀ * D.S n * D.A) = D.B * D.B⁻¹ * ((D.S n)⁻¹ * (D.Bᵀ⁻¹ * D.Bᵀ) * D.S n) * D.A := by simp only [Matrix.mul_assoc]
  rw [left, e, Matrix.mul_inv_rev, Matrix.mul_inv_rev, h, mul_nonsing_inv _ hB, nonsing_inv_mul _ hBt, Matrix.mul_one, nonsing_inv_mul _ hS, Matrix.one_mul, Matrix.one_mul, sub_self]

/-- Acts that all cost something are enough for `lacks_any`. -/
theorem fine (D : Moves k u) (hQ : ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ D.Q *ᵥ x) (hR : ∀ a : u → ℝ, a ≠ 0 → 0 < a ⬝ᵥ D.R *ᵥ a) : ∀ n, (∀ x : k → ℝ, 0 ≤ x ⬝ᵥ D.ric n *ᵥ x) ∧ IsUnit (D.M n).det := by
  have key : ∀ n, (∀ x : k → ℝ, 0 ≤ x ⬝ᵥ D.ric n *ᵥ x) → IsUnit (D.M n).det := fun n h => by
    rw [isUnit_iff_ne_zero]
    intro h0
    obtain ⟨a, ha, h1⟩ := exists_mulVec_eq_zero_iff.2 h0
    have h2 : a ⬝ᵥ D.M n *ᵥ a = a ⬝ᵥ D.R *ᵥ a + (D.B *ᵥ a ⬝ᵥ D.Q *ᵥ (D.B *ᵥ a) + D.B *ᵥ a ⬝ᵥ D.ric n *ᵥ (D.B *ᵥ a)) := by
      rw [M, S, add_mulVec, dotProduct_add, ← dotProduct_add (D.B *ᵥ a), ← add_mulVec, Matrix.mul_assoc, ← mulVec_mulVec, dotProduct_mulVec a D.Bᵀ, vecMul_transpose, ← mulVec_mulVec]
    rw [h1, dotProduct_zero] at h2
    have := hR a ha; have := hQ (D.B *ᵥ a); have := h (D.B *ᵥ a)
    linarith
  have ok : ∀ n, ∀ x : k → ℝ, 0 ≤ x ⬝ᵥ D.ric n *ᵥ x := fun n => by
    induction n with
    | zero => intro x; simp [ric]
    | succ n ih =>
      intro x
      have h1 := D.square n (key n ih) x 0 (D.best n x 0)
      have h2 := hQ (D.A *ᵥ x + D.B *ᵥ D.best n x 0); have h3 := ih (D.A *ᵥ x + D.B *ᵥ D.best n x 0)
      have h4 : 0 ≤ D.best n x 0 ⬝ᵥ D.R *ᵥ D.best n x 0 := by
        by_cases h : D.best n x 0 = 0
        · rw [h]; simp
        · exact (hR _ h).le
      simp only [mulVec_zero, dotProduct_zero, sub_self, S, add_mulVec, dotProduct_add] at h1
      linarith
  exact fun n => ⟨ok n, key n (ok n)⟩
end Moves
end LinearBody
end Bamdp

#print axioms Bamdp.LinearBody.least_any
#print axioms Bamdp.LinearBody.pair_ge
#print axioms Bamdp.LinearBody.pair_le
#print axioms Bamdp.LinearBody.owe_wide
#print axioms Bamdp.LinearBody.lacks
#print axioms Bamdp.LinearBody.lacks_on
#print axioms Bamdp.LinearBody.near_circle
#print axioms Bamdp.LinearBody.two
#print axioms Bamdp.LinearBody.act_owes
#print axioms Bamdp.LinearBody.floor
#print axioms Bamdp.LinearBody.told
#print axioms Bamdp.LinearBody.later
#print axioms Bamdp.LinearBody.later_even
#print axioms Bamdp.LinearBody.near_later
#print axioms Bamdp.LinearBody.both
#print axioms Bamdp.LinearBody.ratio
#print axioms Bamdp.LinearBody.fits
#print axioms Bamdp.LinearBody.one_objective
#print axioms Bamdp.LinearBody.quiet
#print axioms Bamdp.LinearBody.quiet_start
#print axioms Bamdp.LinearBody.U_size
#print axioms Bamdp.LinearBody.Moves.lacks_any
#print axioms Bamdp.LinearBody.Moves.certainty
#print axioms Bamdp.LinearBody.Moves.undone
#print axioms Bamdp.LinearBody.Moves.fine
