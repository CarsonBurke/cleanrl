import BamdpLadder
import BamdpPlainHead

/-!
# One life as the teacher of a critic

`BamdpLadder` prices an act by a critic `Φ` over the record: the MEAN of `Φ - pay - Φ(next)`. A life shows one draw of it at each act. How noisy are the draws over a life, what does a piece learned from them miss, and what must chance cost?

The noise. `π` is the agent, `earn π` its own mean pay to come.
* `split_noise`: the root of the variances of the draws, added up along the life, is that of the chance in the agent's own pay and moves, up to `g`, the most `Φ` is above `earn π` at a record that can come. `g` for the first critic `n M` grows with the life, and a wrong critic can be far quieter than that part (`UntilWrongCourse.News.gap`). `ladder_noise`: at rung `k` that is `κ (1 - 1/κ)^k` times what the first critic was too high by.
* `chance_is_spread`: the other part is the variance of all the agent is paid in the life. No critic makes it less. `chance_le`: as the length at most, times the square of what one act can change (`LittleChance.chance_life` for less).
* `chance_or_news`: with a posterior for the chances it is two parts again, the variance of pay within each world, and that BETWEEN the worlds of what the agent is paid there. `news_alone`: the second may be `N² / 4` where no world has any chance.
* `Course`, `Course.noise_le`: why the rest has no length. What is still to be paid, at prices that are never negative, is a martingale but for the prices, and they add up to its start. `Course.noise_eq` has it exactly; `start_not_enough`: the most that can be to come can't be replaced by its mean.

A piece fitted from the one life.
* `piece_from_life`: the plain write from its own word, on `Φ - earn π` linear in features. Squared Bellman errors over the life: `4 B |W|²`, and twice the variance of the agent's pay, each rung's agent having its own. `comes_back`: with the step 1/2 that second part is real, a quarter of the chance at every act. With small steps `β` it is `β L` times the variance if the act settles how features change (`UntilWrongCourse.small_step`); where chance moves the features the bias stays at any step (`Biased`). This judges the agent's own acts: it is a rung only if that agent is the best (`rung_iff_best`).
* `price_from_life`: the filter on the price itself has `d log N` in place of `N`. If the price is that of a piece, its features are mean changes, which ask for the chances. `sizes_le`: from squares to sizes, `√(N ·)`.
* `ladder_nearly`: errors that are added and not a part of the price. They don't pile up over rungs; those of one rung, added up along the life, stay as a floor.
* `Course.buys`, `no_error_no_knowledge`: a critic that changes as it goes can be right on the equation at every act and know nothing.

What chance must cost.
* `root_dims`: `√(d N) / 12` for `d` fair coins, against being TOLD the world, whoever acts. `Checks.Coin.root_lost` is `d = 1`.

What it does not say.
* That a rung can be had from one life. `piece_from_life` learns what the agent's own acts leave (`Fits.pays`). `Fits.below`, no act cheaper than what it takes off the piece, is asked at acts and records the life didn't have.
* That `ladder_nearly` takes a piece that is still being learned. Its piece is fixed as a function of the record; one with weights that move pays for each change of mind too (`Course.buys`).
* A lower bound against the best agent over the record. `root_dims` is none: that agent pays it too, and is met exactly (`best_met`). It is what being told is worth, and says nothing on `Φ - best`.
* `D` in the lower bound: there is one state but for the clock, and chance in pay alone.
Only telescoping: `Course.silence`, `Course.mean_falls`, `Course.buys`, `ahead_price`. Not new in kind: the law of total variance along a life (Sobel 1982; Lattimore, Hutter 2012; Azar, Osband, Munos 2017), bounds by the loss and not the length (first-order regret), the potential of an increasing process (Garsia; Dellacherie, Meyer), comparing the noise of a high critic with that of the agent's own value (Zanette, Brunskill 2019; Zhang, Ji, Du 2021), chance within worlds and spread between them (O'Donoghue et al. 2018), the residual write and its bias (Baird 1995), `√(d N)` from separate coins (Auer et al. 2002; Dani, Hayes, Kakade 2008).
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace OneCourse
open UntilWrong (Step World tot tot_nil tot_cons avg_le avg_const mean_le mean_add mean_mul mean_const)
open SecondHead (Claims mid luck off along)

/-! ### One course: a chain that pays as it goes -/

section Course
variable {X O : Type*} [Fintype O]

/-- The mean over `N` steps from `x₀`. There is nothing to choose: the acts are the agent's own, and are part of the chain. -/
def run (w : World X Unit O) (F : List (Step X Unit) → ℝ) (N : ℕ) (x₀ : X) : ℝ := w.mean (fun _ _ => ()) F N [] x₀

/-- **`U` is what is still to be paid, in the mean**, at every state that can come. `Can` holds the start and what follows with a chance above nought. Prices aren't negative. -/
structure Course (w : World X Unit O) (U : X → ℝ) (Can : X → Prop) (x₀ : X) : Prop where
  start : Can x₀
  on : ∀ x o, Can x → 0 < w.p x () o → Can (w.next x () o)
  eq : ∀ x, Can x → U x = ∑ o, w.p x () o * (w.pay x () o + U (w.next x () o))
  U_nonneg : ∀ x, Can x → 0 ≤ U x
  price : ∀ x o, Can x → 0 < w.p x () o → 0 ≤ w.pay x () o

/-- Price paid and change in `U`. -/
def jump (U : X → ℝ) (s : Step X Unit) : ℝ := s.r + U s.y - U s.x

def noise (U : X → ℝ) : List (Step X Unit) → ℝ := along fun _ s => jump U s ^ 2

/-- Where a record ends. -/
def last (x₀ : X) : List (Step X Unit) → X
  | [] => x₀
  | s :: _ => s.y

variable {w : World X Unit O} {U : X → ℝ} {Can : X → Prop} {x₀ : X} {u F : ℝ}

lemma avg_le' {x : X} {f g : O → ℝ} (h : ∀ o, 0 < w.p x () o → f o ≤ g o) : ∑ o, w.p x () o * f o ≤ ∑ o, w.p x () o * g o :=
  sum_le_sum fun o _ => by
    rcases (w.pos x () o).eq_or_lt with e | e
    · rw [← e, zero_mul, zero_mul]
    · exact mul_le_mul_of_nonneg_left (h o e) e.le

/-- Telescoping, from above: `Φ` pays for `h`. -/
lemma pays_for {h : List (Step X Unit) → Step X Unit → ℝ} {Φ : List (Step X Unit) → X → ℝ} (hon : ∀ x o, Can x → 0 < w.p x () o → Can (w.next x () o)) (h0 : ∀ R x, Can x → 0 ≤ Φ R x)
    (hs : ∀ R x, Can x → ∑ o, w.p x () o * (h R (w.step x () o) + Φ (w.step x () o :: R) (w.next x () o)) ≤ Φ R x) :
    ∀ n R x, Can x → w.mean (fun _ _ => ()) (along h) n R x ≤ along h R + Φ R x
  | 0, R, x, hx => le_add_of_nonneg_right (h0 R x hx)
  | n + 1, R, x, hx => by
    refine (avg_le' fun o ho => pays_for hon h0 hs n _ _ (hon x o hx ho)).trans ?_
    have e : ∀ o, w.p x () o * (along h (w.step x () o :: R) + Φ (w.step x () o :: R) (w.next x () o)) = w.p x () o * (h R (w.step x () o) + Φ (w.step x () o :: R) (w.next x () o)) + w.p x () o * along h R := fun o => by
      simp only [along]; ring
    simp only [e, sum_add_distrib, avg_const]
    linarith [hs R x hx]

/-- Telescoping, exactly. -/
lemma telescopes {h : List (Step X Unit) → Step X Unit → ℝ} {Φ : X → ℝ} (hon : ∀ x o, Can x → 0 < w.p x () o → Can (w.next x () o))
    (hs : ∀ R x, Can x → ∑ o, w.p x () o * (h R (w.step x () o) + Φ (w.next x () o)) = Φ x) :
    ∀ n R x, Can x → last x₀ R = x → w.mean (fun _ _ => ()) (fun R => along h R + Φ (last x₀ R)) n R x = along h R + Φ x
  | 0, R, x, _, hl => by simp only [World.mean, hl]
  | n + 1, R, x, hx, hl => by
    have e : ∀ o, w.p x () o * w.mean (fun _ _ => ()) (fun R => along h R + Φ (last x₀ R)) n (w.step x () o :: R) (w.next x () o) =
        w.p x () o * (h R (w.step x () o) + Φ (w.next x () o)) + w.p x () o * along h R := fun o => by
      rcases (w.pos x () o).eq_or_lt with e | e
      · rw [← e]; simp
      · rw [telescopes hon hs n _ _ (hon x o hx e) rfl]; simp only [along]; ring
    simp only [World.mean, e, sum_add_distrib, avg_const, hs R x hx]; ring

lemma run_add (F G : List (Step X Unit) → ℝ) (N) : run w (fun R => F R + G R) N x₀ = run w F N x₀ + run w G N x₀ := mean_add F G N [] x₀
lemma run_mul (b : ℝ) (F : List (Step X Unit) → ℝ) (N) : run w (fun R => b * F R) N x₀ = b * run w F N x₀ := mean_mul b F N [] x₀

/-- **Price paid and change in `U` come to nought in the mean**, at each step. -/
theorem Course.fair (h : Course w U Can x₀) {x : X} (hx : Can x) : ∑ o, w.p x () o * jump U (w.step x () o) = 0 := by
  have e : ∀ o, w.p x () o * jump U (w.step x () o) = w.p x () o * (w.pay x () o + U (w.next x () o)) - w.p x () o * U x := fun o => by simp only [jump, World.step]; ring
  simp only [e, sum_sub_distrib, avg_const, ← h.eq x hx, sub_self]

lemma Course.sq (h : Course w U Can x₀) {x : X} (hx : Can x) : ∑ o, w.p x () o * jump U (w.step x () o) ^ 2 = ∑ o, w.p x () o * (w.pay x () o + U (w.next x () o)) ^ 2 - U x ^ 2 := by
  have e : ∀ o, w.p x () o * jump U (w.step x () o) ^ 2 = w.p x () o * (w.pay x () o + U (w.next x () o)) ^ 2 - 2 * U x * (w.p x () o * (w.pay x () o + U (w.next x () o))) + w.p x () o * U x ^ 2 := fun o => by
    simp only [jump, World.step]; ring
  simp only [e, sum_add_distrib, sum_sub_distrib, avg_const, ← mul_sum, ← h.eq x hx]; ring

/-- `U` falls in the mean by what is paid: whoever says nothing is off, act by act, by the price, and so by `U` of the start in all. Telescoping only. -/
theorem Course.silence (h : Course w U Can x₀) (N : ℕ) : run w (along fun _ s => ∑ o, w.p s.x () o * w.pay s.x () o) N x₀ + run w (fun R => U (last x₀ R)) N x₀ = U x₀ := by
  rw [← run_add]
  refine (telescopes (h := fun _ s => ∑ o, w.p s.x () o * w.pay s.x () o) (Φ := U) h.on (fun R x hx => ?_) N [] x₀ h.start rfl).trans (by simp [along])
  rw [h.eq x hx]
  simp only [World.step, mul_add, sum_add_distrib, avg_const]

/-- What a mean over records at one time can show of `U` is never more than its start. -/
theorem Course.mean_falls (h : Course w U Can x₀) (N : ℕ) : run w (fun R => U (last x₀ R)) N x₀ ≤ U x₀ := by
  have h1 := pays_for (h := fun _ s => -∑ o, w.p s.x () o * w.pay s.x () o) (Φ := fun _ _ => 0) h.on (fun _ _ _ => le_rfl) (fun R x hx => by
    have : 0 ≤ ∑ o, w.p x () o * w.pay x () o := by simpa using avg_le' (w := w) (x := x) (f := fun _ => 0) fun o ho => h.price x o hx ho
    simp only [World.step, add_zero, avg_const]; linarith) N [] x₀ h.start
  have e : (along fun (_ : List (Step X Unit)) (s : Step X Unit) => -∑ o, w.p s.x () o * w.pay s.x () o) = fun R => -1 * along (fun _ s => ∑ o, w.p s.x () o * w.pay s.x () o) R := by
    funext R
    induction R with
    | nil => simp [along]
    | cons s R ih => simp only [along, ih]; ring
  rw [e, mean_mul] at h1
  have h2 := h.silence N
  simp only [run, along] at h1 h2 ⊢; linarith

/-- **The noise of one course, exactly**, for a price known at the act: price paid times twice what is left (less the price), added up, less the square of the start. No length, and no largest `U`: what counts is `U` as the price meets it. -/
theorem Course.noise_eq (h : Course w U Can x₀) {c : X → ℝ} (hc : ∀ x o, Can x → 0 < w.p x () o → w.pay x () o = c x) (N : ℕ) :
    run w (noise U) N x₀ = run w (along fun _ s => c s.x * (2 * U s.x - c s.x)) N x₀ + run w (fun R => U (last x₀ R) ^ 2) N x₀ - U x₀ ^ 2 := by
  have h1 := telescopes (x₀ := x₀) (h := fun _ s => jump U s ^ 2 + -1 * (c s.x * (2 * U s.x - c s.x))) (Φ := fun x => -1 * U x ^ 2) h.on (fun R x hx => by
    have pc : ∀ (g : ℝ → ℝ → ℝ), ∑ o, w.p x () o * g (w.pay x () o) (U (w.next x () o)) = ∑ o, w.p x () o * g (c x) (U (w.next x () o)) := fun g => sum_congr rfl fun o _ => by
      rcases (w.pos x () o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · rw [hc x o hx e]
    have h2 := h.sq hx
    have h3 := h.eq x hx
    rw [pc fun a b => (a + b) ^ 2] at h2
    rw [pc fun a b => a + b] at h3
    have e1 : ∀ o, w.p x () o * (c x + U (w.next x () o)) ^ 2 = w.p x () o * c x ^ 2 + 2 * c x * (w.p x () o * U (w.next x () o)) + w.p x () o * U (w.next x () o) ^ 2 := fun o => by ring
    simp only [e1, sum_add_distrib, ← mul_sum, avg_const] at h2
    simp only [mul_add, sum_add_distrib, avg_const] at h3
    have e2 : ∀ o, w.p x () o * (jump U (w.step x () o) ^ 2 + -1 * (c (w.step x () o).x * (2 * U (w.step x () o).x - c (w.step x () o).x)) + -1 * U (w.next x () o) ^ 2) =
        w.p x () o * jump U (w.step x () o) ^ 2 + w.p x () o * (-(c x * (2 * U x - c x))) - w.p x () o * U (w.next x () o) ^ 2 := fun o => by simp only [World.step]; ring
    simp only [e2, sum_add_distrib, sum_sub_distrib, avg_const, h2]
    have : ∑ o, w.p x () o * U (w.next x () o) = U x - c x := by linarith
    rw [this]; ring) N [] x₀ h.start rfl
  have e : ∀ R : List (Step X Unit), along (fun _ s => jump U s ^ 2 + -1 * (c s.x * (2 * U s.x - c s.x))) R = noise U R + -1 * along (fun _ s => c s.x * (2 * U s.x - c s.x)) R := by
    intro R
    induction R with
    | nil => simp [noise, along]
    | cons s R ih => simp only [noise, along] at ih ⊢; rw [ih]; ring
  simp only [e] at h1
  rw [mean_add (F := fun R => noise U R + -1 * along (fun _ s => c s.x * (2 * U s.x - c s.x)) R) (G := fun R => -1 * U (last x₀ R) ^ 2), mean_add, mean_mul, mean_mul] at h1
  simp only [noise, along] at h1
  simp only [run, noise]; linarith

/-- **The loss sets the noise, not the length of the life.** `u`: the most that can still be to come at a state that can come. -/
theorem Course.noise_le (h : Course w U Can x₀) {c : X → ℝ} (hc : ∀ x o, Can x → 0 < w.p x () o → w.pay x () o = c x) (hu : ∀ x, Can x → U x ≤ u) (N : ℕ) :
    run w (noise U) N x₀ ≤ U x₀ * (2 * u - U x₀) := by
  refine (pays_for (h := fun _ s => jump U s ^ 2) (Φ := fun _ x => U x * (2 * u - U x)) h.on (fun _ x hx => mul_nonneg (h.U_nonneg x hx) (by linarith [h.U_nonneg x hx, hu x hx])) (fun R x hx => ?_) N [] x₀ h.start).trans (by simp [along])
  have hp : 0 ≤ ∑ o, w.p x () o * w.pay x () o := by simpa using avg_le' (w := w) (x := x) (f := fun _ => 0) fun o ho => h.price x o hx ho
  have hcp : ∑ o, w.p x () o * w.pay x () o = c x := by
    rw [← avg_const (w := w) (x := x) (a := ()) (c x)]
    exact sum_congr rfl fun o _ => by
      rcases (w.pos x () o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · rw [hc x o hx e]
  have e1 : ∑ o, w.p x () o * (w.pay x () o + U (w.next x () o)) ^ 2 = c x ^ 2 + 2 * c x * ∑ o, w.p x () o * U (w.next x () o) + ∑ o, w.p x () o * U (w.next x () o) ^ 2 := by
    rw [mul_sum, ← avg_const (w := w) (x := x) (a := ()) (c x ^ 2), ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun o _ => by
      rcases (w.pos x () o).eq_or_lt with e | e
      · rw [← e]; ring
      · rw [hc x o hx e]; ring
  have h2 := h.sq hx
  have h3 := h.eq x hx
  simp only [mul_add, sum_add_distrib, hcp] at h3
  rw [e1] at h2
  have e2 : ∀ o, w.p x () o * (jump U (w.step x () o) ^ 2 + U (w.next x () o) * (2 * u - U (w.next x () o))) = w.p x () o * jump U (w.step x () o) ^ 2 + 2 * u * (w.p x () o * U (w.next x () o)) - w.p x () o * U (w.next x () o) ^ 2 := fun o => by ring
  simp only [e2, sum_sub_distrib, sum_add_distrib, ← mul_sum, h2]
  have h4 : ∑ o, w.p x () o * U (w.next x () o) = U x - c x := by linarith
  rw [h4]
  rw [hcp] at hp
  nlinarith [mul_nonneg hp (sub_nonneg.2 (hu x hx)), sq_nonneg (c x)]

/-- **And with a price that is only told, or judged, after the act**, `F` at most: `F` times the start more. -/
theorem Course.noise_judged (h : Course w U Can x₀) (hF : ∀ x o, Can x → 0 < w.p x () o → w.pay x () o ≤ F) (hF0 : 0 ≤ F) (hu : ∀ x, Can x → U x ≤ u) (N : ℕ) :
    run w (noise U) N x₀ ≤ U x₀ * (F + 2 * u - U x₀) := by
  refine (pays_for (h := fun _ s => jump U s ^ 2) (Φ := fun _ x => U x * (F + 2 * u - U x)) h.on (fun _ x hx => mul_nonneg (h.U_nonneg x hx) (by linarith [h.U_nonneg x hx, hu x hx])) (fun R x hx => ?_) N [] x₀ h.start).trans (by simp [along])
  have h2 := h.sq hx
  have h3 := h.eq x hx
  have e2 : ∀ o, w.p x () o * (jump U (w.step x () o) ^ 2 + U (w.next x () o) * (F + 2 * u - U (w.next x () o))) = w.p x () o * jump U (w.step x () o) ^ 2 + w.p x () o * (U (w.next x () o) * (F + 2 * u - U (w.next x () o))) := fun o => by ring
  simp only [e2, sum_add_distrib, h2]
  have h4 : ∑ o, w.p x () o * ((w.pay x () o + U (w.next x () o)) ^ 2 + U (w.next x () o) * (F + 2 * u - U (w.next x () o))) ≤ ∑ o, w.p x () o * ((F + 2 * u) * (w.pay x () o + U (w.next x () o))) := avg_le' fun o ho => by
    have h5 := h.price x o hx ho
    have h6 := hF x o hx ho
    have h7 := hu _ (h.on x o hx ho)
    nlinarith [mul_nonneg h5 (sub_nonneg.2 h6), mul_nonneg h5 (sub_nonneg.2 h7)]
  have e3 : ∑ o, w.p x () o * ((F + 2 * u) * (w.pay x () o + U (w.next x () o))) = (F + 2 * u) * U x := by rw [h3, mul_sum]; exact sum_congr rfl fun o _ => by ring
  rw [e3] at h4
  simp only [mul_add (w.p x () _) ((w.pay x () _ + _) ^ 2), sum_add_distrib] at h4
  linarith

/-! ### The most that can be to come can't be left out -/

/-- One lot. With chance `q` a hit, that costs 1 at the next step; then nothing more. -/
def lot (q : ℝ) (h0 : 0 ≤ q) (h1 : q ≤ 1) : World (Option Bool) Unit Bool where
  p x _ o := match x with | none => (if o then q else 1 - q) | some _ => (if o then 0 else 1)
  pay x _ _ := if x = some true then 1 else 0
  next _ _ o := some o
  pos x _ o := by rcases x with _ | b <;> cases o <;> simp [h0, h1]
  one x _ := by rcases x with _ | b <;> simp

def lotU (q : ℝ) : Option Bool → ℝ
  | none => q
  | some b => if b then 1 else 0

lemma lot_course (q : ℝ) (h0 : 0 ≤ q) (h1 : q ≤ 1) : Course (lot q h0 h1) (lotU q) (fun _ => True) none where
  start := trivial
  on _ _ _ _ := trivial
  eq x _ := by rcases x with _ | _ | _ <;> simp [lot, lotU]
  U_nonneg x _ := by rcases x with _ | _ | _ <;> simp [lotU, h0]
  price x o _ _ := by simp only [lot]; split_ifs <;> norm_num

/-- **No multiple of the start's square will do**, nor of any mean of `U` at one time (`mean_falls`): a small chance of a large loss is as noisy as the large loss. Prices are 0 or 1 here and known at the act. -/
theorem start_not_enough (C : ℝ) : ∃ (q : ℝ) (h0 : 0 ≤ q) (h1 : q ≤ 1), 0 < q ∧ C * lotU q none ^ 2 < run (lot q h0 h1) (noise (lotU q)) 1 none := by
  have hC : 0 < |C| + 2 := by positivity
  refine ⟨1 / (|C| + 2), by positivity, by rw [div_le_one hC]; linarith [abs_nonneg C], by positivity, ?_⟩
  set q := 1 / (|C| + 2) with hq
  have hq0 : 0 < q := by positivity
  have hqC : q * (|C| + 2) = 1 := by rw [hq]; field_simp
  have e : run (lot q (by positivity) (by rw [hq, div_le_one hC]; linarith [abs_nonneg C])) (noise (lotU q)) 1 none = q * (1 - q) := by
    simp [run, World.mean, noise, along, jump, lot, lotU, World.step]; ring
  rw [e]
  simp only [lotU]
  nlinarith [le_abs_self C, mul_pos hq0 hq0]

/-! ### A critic that learns from itself -/

variable {k : Type*} [Fintype k] [DecidableEq k]

/-- Bootstrapped error at a step of a critic with weights `M`: price and its own word after, less its own word before. -/
def slip (φ : X → k → ℝ) (M : k → ℝ) (s : Step X Unit) : ℝ := s.r + φ s.y ⬝ᵥ M - φ s.x ⬝ᵥ M

/-- What it is off by on the equation at a state, in the mean of what may follow. -/
def miss (w : World X Unit O) (φ : X → k → ℝ) (M : k → ℝ) (x : X) : ℝ := ∑ o, w.p x () o * slip φ M (w.step x () o)

/-- One plain write a step, along the change of features. No width, no second head. -/
noncomputable def critic (φ : X → k → ℝ) (β : ℝ) : List (Step X Unit) → k → ℝ
  | [] => 0
  | s :: R => critic φ β R + (β * slip φ (critic φ β R) s) • (φ s.x - φ s.y)

/-- **A critic that learns from its own word loses no more on the equation, over the whole life, than twice the noise of the course and what it takes to find the weights.** Neither `N` nor the number of features.
Asked for: `U` is linear in features (one `W` for the whole life). `L` bounds the squared change of features in a step. Pay may have any sign, and `U` need not solve anything: what it is off by counts as noise. -/
theorem critic_le (h0 : Can x₀) (hon : ∀ x o, Can x → 0 < w.p x () o → Can (w.next x () o)) {φ : X → k → ℝ} {W : k → ℝ} (hW : ∀ x, Can x → U x = φ x ⬝ᵥ W) {L : ℝ} (hL0 : 0 < L)
    (hL : ∀ x o, Can x → 0 < w.p x () o → (φ x - φ (w.next x () o)) ⬝ᵥ (φ x - φ (w.next x () o)) ≤ L) (N : ℕ) :
    run w (along fun R s => miss w φ (critic φ (1 / (2 * L)) R) s.x ^ 2) N x₀ ≤ 4 * L * (W ⬝ᵥ W) + 2 * run w (noise U) N x₀ := by
  set β := 1 / (2 * L) with hβ
  have hβ0 : 0 < β := by positivity
  have hβL : β * L = 1 / 2 := by rw [hβ]; field_simp
  have h1 := pays_for (h := fun R s => miss w φ (critic φ β R) s.x ^ 2 + -2 * jump U s ^ 2) (Φ := fun R _ => 4 * L * ((critic φ β R - W) ⬝ᵥ (critic φ β R - W))) hon
    (fun R x _ => mul_nonneg (by positivity) (sum_nonneg fun _ _ => mul_self_nonneg _)) (fun R x hx => by
      set M := critic φ β R with hM
      have jensen : miss w φ M x ^ 2 ≤ ∑ o, w.p x () o * slip φ M (w.step x () o) ^ 2 := by
        have h2 : 0 ≤ ∑ o, w.p x () o * (slip φ M (w.step x () o) - miss w φ M x) ^ 2 := sum_nonneg fun o _ => mul_nonneg (w.pos x () o) (sq_nonneg _)
        have e : ∀ o, w.p x () o * (slip φ M (w.step x () o) - miss w φ M x) ^ 2 = w.p x () o * slip φ M (w.step x () o) ^ 2 - 2 * miss w φ M x * (w.p x () o * slip φ M (w.step x () o)) + w.p x () o * miss w φ M x ^ 2 := fun o => by ring
        have e' : ∑ o, w.p x () o * slip φ M (w.step x () o) = miss w φ M x := rfl
        simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum, avg_const, e'] at h2; linarith
      have hstep : ∑ o, w.p x () o * (slip φ M (w.step x () o) ^ 2 + -2 * jump U (w.step x () o) ^ 2 + 4 * L * ((critic φ β (w.step x () o :: R) - W) ⬝ᵥ (critic φ β (w.step x () o :: R) - W))) ≤
          ∑ o, w.p x () o * (4 * L * ((M - W) ⬝ᵥ (M - W))) := avg_le' fun o ho => by
        have h2 := SecondHead.write_step hβ0.le (hL x o hx ho) M W (w.pay x () o)
        have e1 : w.pay x () o - (φ x - φ (w.next x () o)) ⬝ᵥ M = slip φ M (w.step x () o) := by simp only [slip, World.step, sub_dotProduct]; ring
        have e2 : w.pay x () o - (φ x - φ (w.next x () o)) ⬝ᵥ W = jump U (w.step x () o) := by
          simp only [jump, World.step, sub_dotProduct, hW x hx, hW _ (hon x o hx ho)]; ring
        rw [e1, e2, hβL] at h2
        have e3 : critic φ β (w.step x () o :: R) = M + (β * slip φ M (w.step x () o)) • (φ x - φ (w.next x () o)) := rfl
        rw [e3]
        have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 4 * L)
        have e4 : ∀ z : ℝ, 4 * L * (β * z) = 2 * z := fun z => by rw [← mul_assoc, mul_assoc 4 L β, mul_comm L β, hβL]; ring
        rw [mul_add, mul_add, e4, show β * (1 - 1 / 2) * slip φ M (w.step x () o) ^ 2 = β * (1 / 2 * slip φ M (w.step x () o) ^ 2) by ring, e4] at h3
        linarith
      rw [avg_const] at hstep
      have e5 : ∀ o, (w.step x () o).x = x := fun _ => rfl
      simp only [e5, mul_add, sum_add_distrib, avg_const] at hstep ⊢
      linarith) N [] x₀ h0
  have e : (along fun R s => miss w φ (critic φ β R) s.x ^ 2 + -2 * jump U s ^ 2) = fun R => along (fun R s => miss w φ (critic φ β R) s.x ^ 2) R + -2 * noise U R := by
    funext R
    induction R with
    | nil => simp [noise, along]
    | cons s R ih => simp only [noise, along] at ih ⊢; rw [ih]; ring
  rw [e, mean_add, mean_mul] at h1
  simp only [along, critic, zero_sub, neg_dotProduct_neg, noise, mul_zero, add_zero, zero_add] at h1
  simp only [run, noise]; linarith

/-- **What little error on the equation buys.** `V R` is the critic after record `R`. The start is off by its errors on the equation AND by what it changed its mind by at the places it came to. Telescoping only. -/
theorem Course.buys (h : Course w U Can x₀) (V : List (Step X Unit) → X → ℝ) (N : ℕ) :
    U x₀ - V [] x₀ = run w (along fun R s => ∑ o, w.p s.x () o * (w.pay s.x () o + V R (w.next s.x () o)) - V R s.x) N x₀ + run w (along fun R s => V (s :: R) s.y - V R s.y) N x₀
      + run w (fun R => U (last x₀ R)) N x₀ - run w (fun R => V R (last x₀ R)) N x₀ := by
  have key : ∀ n R x, Can x → last x₀ R = x → w.mean (fun _ _ => ()) (fun R => along (fun R s => ∑ o, w.p s.x () o * (w.pay s.x () o + V R (w.next s.x () o)) - V R s.x) R + (along (fun R s => V (s :: R) s.y - V R s.y) R + (U (last x₀ R) + -1 * V R (last x₀ R)))) n R x =
      along (fun R s => ∑ o, w.p s.x () o * (w.pay s.x () o + V R (w.next s.x () o)) - V R s.x) R + (along (fun R s => V (s :: R) s.y - V R s.y) R + (U x + -1 * V R x)) := by
    intro n
    induction n with
    | zero => intro R x _ hl; simp only [World.mean, hl]
    | succ n ih =>
      intro R x hx hl
      have e : ∀ o, w.p x () o * w.mean (fun _ _ => ()) (fun R => along (fun R s => ∑ o, w.p s.x () o * (w.pay s.x () o + V R (w.next s.x () o)) - V R s.x) R + (along (fun R s => V (s :: R) s.y - V R s.y) R + (U (last x₀ R) + -1 * V R (last x₀ R)))) n (w.step x () o :: R) (w.next x () o) =
          w.p x () o * (∑ o, w.p x () o * (w.pay x () o + V R (w.next x () o)) - V R x + along (fun R s => ∑ o, w.p s.x () o * (w.pay s.x () o + V R (w.next s.x () o)) - V R s.x) R + along (fun R s => V (s :: R) s.y - V R s.y) R)
            + w.p x () o * (w.pay x () o + U (w.next x () o)) - w.p x () o * (w.pay x () o + V R (w.next x () o)) := fun o => by
        rcases (w.pos x () o).eq_or_lt with e | e
        · rw [← e]; ring
        · rw [ih _ _ (h.on x o hx e) rfl]; simp only [along, World.step]; ring
      simp only [World.mean, e, sum_add_distrib, sum_sub_distrib, avg_const, ← h.eq x hx]; ring
  have h1 := key N [] x₀ h.start rfl
  rw [mean_add, mean_add, mean_add, mean_mul] at h1
  simp only [along] at h1
  simp only [run]; linarith

/-- **No error on the equation at any act of any life, and off at the start by all there is to know.** A critic that changes its mind as it goes can do that: it says 0 before the lot and the truth once the lot is drawn. -/
theorem no_error_no_knowledge : ∃ V : List (Step (Option Bool) Unit) → Option Bool → ℝ, ∀ (q : ℝ) (h0 : 0 ≤ q) (h1 : q ≤ 1),
    (∀ R x, (R = [] ↔ x = none) → ∑ o, (lot q h0 h1).p x () o * ((lot q h0 h1).pay x () o + V R ((lot q h0 h1).next x () o)) - V R x = 0) ∧ lotU q none - V [] none = q := by
  refine ⟨fun R x => if R = [] then 0 else if x = some true then 1 else 0, fun q h0 h1 => ⟨fun R x hx => ?_, by simp [lotU]⟩⟩
  rcases x with _ | _ | _
  · simp [lot, hx.2 rfl]
  · have : R ≠ [] := fun e => by simpa using hx.1 e
    simp [lot, this]
  · have : R ≠ [] := fun e => by simpa using hx.1 e
    simp [lot, this]
end Course

/-! ### The draws of a critic over the record -/

section Draws
open Ladder
variable {H A O : Type*} [Fintype O]

section Defs
variable (L : Life H A O) (π : ℕ → H → A)

/-- The mean of `f` added up over the acts that are left. -/
noncomputable def ahead (f : ℕ → H → ℝ) : ℕ → H → ℝ
  | 0, _ => 0
  | n + 1, h => f n h + ∑ o, L.p h (π n h) o * ahead f n (L.next h (π n h) o)

/-- What a life shows of the price: one draw of it. -/
def draw (Φ : ℕ → H → ℝ) (n : ℕ) (h : H) (o : O) : ℝ := Φ (n + 1) h - (L.pay h (π n h) o + Φ n (L.next h (π n h) o))

/-- The variance of that draw. With `Φ = earn L π` it is the chance in the agent's own pay and moves, whatever the critic. -/
noncomputable def spread (Φ : ℕ → H → ℝ) (n : ℕ) (h : H) : ℝ := ∑ o, L.p h (π n h) o * (draw L π Φ n h o - price L Φ n h (π n h)) ^ 2

/-- The variance of `G` at the next record. -/
noncomputable def sway (G : ℕ → H → ℝ) (n : ℕ) (h : H) : ℝ := ∑ o, L.p h (π n h) o * (G n (L.next h (π n h) o) - ∑ o, L.p h (π n h) o * G n (L.next h (π n h) o)) ^ 2

/-- The mean of `F` of all that is still paid. -/
noncomputable def odds : (ℝ → ℝ) → ℕ → H → ℝ
  | F, 0, _ => F 0
  | F, n + 1, h => ∑ o, L.p h (π n h) o * odds (fun z => F (L.pay h (π n h) o + z)) n (L.next h (π n h) o)

/-- The records that can come, with the acts that are then left. -/
inductive Comes (N : ℕ) (h₀ : H) : ℕ → H → Prop
  | start : Comes N h₀ N h₀
  | step {n h o} : Comes N h₀ (n + 1) h → 0 < L.p h (π n h) o → Comes N h₀ n (L.next h (π n h) o)

/-- The agent's life as a chain that carries the acts left. It pays `c`, whatever is to be learned from. -/
def own (c : ℕ → H → O → ℝ) : World (ℕ × H) Unit O where
  p x _ o := L.p x.2 (π (x.1 - 1) x.2) o
  pay x _ o := match x with | (0, _) => 0 | (n + 1, h) => c n h o
  next x _ o := match x with | (0, h) => (0, h) | (n + 1, h) => (n, L.next h (π n h) o)
  pos _ _ _ := L.nn _ _ _
  one _ _ := L.one _ _
end Defs

variable {L : Life H A O} {π : ℕ → H → A} {Φ Ψ G : ℕ → H → ℝ} {N : ℕ} {h₀ : H}

lemma one_mean (h : H) (a : A) (b : ℝ) : ∑ o, L.p h a o * b = b := by rw [← sum_mul, L.one, one_mul]

lemma ahead_le {f g : ℕ → H → ℝ} (hf : ∀ n h, f n h ≤ g n h) : ∀ n h, ahead L π f n h ≤ ahead L π g n h
  | 0, _ => le_rfl
  | n + 1, h => add_le_add (hf n h) (sum_le_sum fun _ _ => mul_le_mul_of_nonneg_left (ahead_le hf n _) (L.nn _ _ _))

lemma ahead_nonneg {f : ℕ → H → ℝ} (hf : ∀ n h, 0 ≤ f n h) : ∀ n h, 0 ≤ ahead L π f n h
  | 0, _ => le_rfl
  | n + 1, h => add_nonneg (hf n h) (sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (ahead_nonneg hf n _))

lemma ahead_add (f g : ℕ → H → ℝ) (a b : ℝ) : ∀ n h, ahead L π (fun n h => a * f n h + b * g n h) n h = a * ahead L π f n h + b * ahead L π g n h
  | 0, _ => by simp [ahead]
  | n + 1, h => by
    simp only [ahead, ahead_add f g a b n, mul_add, mul_sum, sum_add_distrib]
    rw [sum_congr rfl fun o _ => mul_left_comm (L.p h (π n h) o) a _, sum_congr rfl fun o _ => mul_left_comm (L.p h (π n h) o) b _]; ring

/-- The prices of an agent's acts add up to what the critic is above what it earns. Telescoping only. -/
lemma ahead_price (h0 : ∀ h, Φ 0 h = 0) : ∀ n h, ahead L π (fun n h => price L Φ n h (π n h)) n h = Φ n h - earn L π n h
  | 0, h => by simp [ahead, earn, h0]
  | n + 1, h => by
    rw [ahead, sum_congr rfl fun o _ => by rw [ahead_price h0 n]]
    simp only [price, earn, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib]; ring

/-- A chain's sum of what reads the step alone. -/
lemma run_ahead {c : ℕ → H → O → ℝ} {g : Step (ℕ × H) Unit → ℝ} {f : ℕ → H → ℝ} (hg : ∀ n h, ∑ o, L.p h (π n h) o * g ((own L π c).step (n + 1, h) () o) = f n h) :
    ∀ n R h, (own L π c).mean (fun _ _ => ()) (along fun _ s => g s) n R (n, h) = along (fun _ s => g s) R + ahead L π f n h
  | 0, R, h => by simp [World.mean, ahead]
  | n + 1, R, h => by
    have e : ∀ o, (own L π c).p (n + 1, h) () o * (own L π c).mean (fun _ _ => ()) (along fun _ s => g s) n ((own L π c).step (n + 1, h) () o :: R) ((own L π c).next (n + 1, h) () o) =
        L.p h (π n h) o * g ((own L π c).step (n + 1, h) () o) + L.p h (π n h) o * along (fun _ s => g s) R + L.p h (π n h) o * ahead L π f n (L.next h (π n h) o) := fun o => by
      rw [show (own L π c).next (n + 1, h) () o = (n, L.next h (π n h) o) from rfl, run_ahead hg n]
      simp only [along, own, Nat.add_sub_cancel]; ring
    simp only [World.mean, e, sum_add_distrib, hg, one_mean, ahead]; ring

lemma comes_on {c : ℕ → H → O → ℝ} : ∀ (x : ℕ × H) o, Comes L π N h₀ x.1 x.2 → 0 < (own L π c).p x () o → Comes L π N h₀ ((own L π c).next x () o).1 ((own L π c).next x () o).2
  | (0, _), _, hx, _ => hx
  | (_ + 1, _), _, hx, ho => hx.step ho

/-- **What a critic is above its agent's pay runs down as a course**: the price is known at the act and is never below nought. -/
lemma rest_course (hΦ : Top L Φ) : Course (own L π fun n h _ => price L Φ n h (π n h)) (fun x => Φ x.1 x.2 - earn L π x.1 x.2) (fun x => Comes L π N h₀ x.1 x.2) (N, h₀) where
  start := .start
  on := comes_on
  eq := fun ⟨n, h⟩ _ => by
    rcases n with _ | n
    · simp [own, hΦ.1, earn]
    · simp only [own, price, earn, Nat.add_sub_cancel, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, one_mean]; ring
  U_nonneg x _ := sub_nonneg.2 (earn_le hΦ π _ _)
  price := fun ⟨n, h⟩ _ _ _ => by
    rcases n with _ | n
    · exact le_rfl
    · exact hΦ.2 n h _

/-- **The part of the unlearned rest**, over the whole life: no more than the square of the most the critic is above the agent's pay at a record that can come. No length. -/
theorem rest_le (hΦ : Top L Φ) {g : ℝ} (hg : ∀ n h, Comes L π N h₀ n h → Φ n h - earn L π n h ≤ g) : ahead L π (sway L π fun n h => Φ n h - earn L π n h) N h₀ ≤ g ^ 2 := by
  have h1 := (rest_course (π := π) (N := N) (h₀ := h₀) hΦ).noise_le (c := fun x => match x with | (0, _) => 0 | (n + 1, h) => price L Φ n h (π n h)) (fun ⟨n, h⟩ _ _ _ => by rcases n with _ | n <;> rfl) (fun x hx => hg x.1 x.2 hx) N
  have h2 := run_ahead (L := L) (π := π) (c := fun n h _ => price L Φ n h (π n h)) (g := fun s => jump (fun x : ℕ × H => Φ x.1 x.2 - earn L π x.1 x.2) s ^ 2) (f := sway L π fun n h => Φ n h - earn L π n h) (fun n h => by
    refine sum_congr rfl fun o _ => ?_
    simp only [jump, World.step, own, price, earn, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib]; ring) N [] h₀
  simp only [run, noise] at h1
  rw [h2] at h1
  simp only [along, zero_add] at h1
  nlinarith [sq_nonneg (g - (Φ N h₀ - earn L π N h₀))]

/-- Two critics side by side: their draws differ in variance by the sway of what lies between them. -/
lemma spread_le {η : ℝ} (hη : 0 < η) (n h) : spread L π Φ n h ≤ (1 + η) * spread L π Ψ n h + (1 + 1 / η) * sway L π (fun n h => Φ n h - Ψ n h) n h := by
  simp only [spread, sway, mul_sum]
  rw [← sum_add_distrib]
  refine sum_le_sum fun o _ => ?_
  set u := draw L π Ψ n h o - price L Ψ n h (π n h) with hu
  set z := Φ n (L.next h (π n h) o) - Ψ n (L.next h (π n h) o) - ∑ o, L.p h (π n h) o * (Φ n (L.next h (π n h) o) - Ψ n (L.next h (π n h) o)) with hz
  have e : draw L π Φ n h o - price L Φ n h (π n h) = u - z := by
    simp only [hu, hz, draw, price, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib]; ring
  have h1 : (u - z) ^ 2 ≤ (1 + η) * u ^ 2 + (1 + 1 / η) * z ^ 2 := by
    have h2 : 0 ≤ (η * u + z) ^ 2 / η := by positivity
    have h3 : (η * u + z) ^ 2 / η = η * u ^ 2 + 2 * u * z + 1 / η * z ^ 2 := by field_simp; ring
    nlinarith
  rw [e]
  have := mul_le_mul_of_nonneg_left h1 (L.nn h (π n h) o)
  linarith

lemma root_le {S V B : ℝ} (hV : 0 ≤ V) (hB : 0 ≤ B) (h : ∀ η, 0 < η → S ≤ (1 + η) * V + (1 + 1 / η) * B) : √S ≤ √V + √B := by
  refine le_of_forall_pos_le_add fun ε hε => ?_
  have ha : 0 < √V + ε / 2 := by positivity
  have hb : 0 < √B + ε / 2 := by positivity
  have h1 := h ((√B + ε / 2) / (√V + ε / 2)) (by positivity)
  have hv : V ≤ (√V + ε / 2) ^ 2 := by nlinarith [Real.sq_sqrt hV, Real.sqrt_nonneg V]
  have hb' : B ≤ (√B + ε / 2) ^ 2 := by nlinarith [Real.sq_sqrt hB, Real.sqrt_nonneg B]
  have h2 := mul_le_mul_of_nonneg_left hv (by positivity : 0 ≤ 1 + (√B + ε / 2) / (√V + ε / 2))
  have h3 := mul_le_mul_of_nonneg_left hb' (by positivity : 0 ≤ 1 + 1 / ((√B + ε / 2) / (√V + ε / 2)))
  have e : (1 + (√B + ε / 2) / (√V + ε / 2)) * (√V + ε / 2) ^ 2 + (1 + 1 / ((√B + ε / 2) / (√V + ε / 2))) * (√B + ε / 2) ^ 2 = (√V + √B + ε) ^ 2 := by field_simp; ring
  exact Real.sqrt_le_iff.2 ⟨by positivity, by linarith⟩

lemma spread_nonneg (Φ : ℕ → H → ℝ) (n h) : 0 ≤ spread L π Φ n h := sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (sq_nonneg _)
lemma sway_nonneg (G : ℕ → H → ℝ) (n h) : 0 ≤ sway L π G n h := sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (sq_nonneg _)

lemma roots_near (Φ Ψ : ℕ → H → ℝ) (n h) : √(ahead L π (spread L π Φ) n h) ≤ √(ahead L π (spread L π Ψ) n h) + √(ahead L π (sway L π fun n h => Φ n h - Ψ n h) n h) :=
  root_le (ahead_nonneg (spread_nonneg Ψ) n h) (ahead_nonneg (sway_nonneg _) n h) fun η hη => by
    rw [← ahead_add]; exact ahead_le (fun n h => spread_le hη n h) n h

/-- **The noise of a critic's draws over one life, split.** Its root is that of the chance in the agent's own pay and moves, up to the most the critic is above the agent's pay.
From below too: no critic is less noisy than that chance but by how wrong it is. -/
theorem split_noise (hΦ : Top L Φ) {g : ℝ} (hg : ∀ n h, Comes L π N h₀ n h → Φ n h - earn L π n h ≤ g) :
    |√(ahead L π (spread L π Φ) N h₀) - √(ahead L π (spread L π (earn L π)) N h₀)| ≤ g := by
  have hg0 : 0 ≤ g := (sub_nonneg.2 (earn_le hΦ π N h₀)).trans (hg N h₀ .start)
  have h1 : √(ahead L π (sway L π fun n h => Φ n h - earn L π n h) N h₀) ≤ g := Real.sqrt_le_iff.2 ⟨hg0, rest_le hΦ hg⟩
  have h2 := roots_near (L := L) (π := π) Φ (earn L π) N h₀
  have h3 := roots_near (L := L) (π := π) (earn L π) Φ N h₀
  have e : (sway L π fun n h => earn L π n h - Φ n h) = sway L π fun n h => Φ n h - earn L π n h := by
    funext n h
    refine sum_congr rfl fun o _ => ?_
    simp only [mul_sub, sum_sub_distrib]; ring
  rw [e] at h3
  exact abs_le.2 ⟨by linarith, by linarith⟩

/-- **Up the ladder**: the part of the rest shrinks with the rungs, the part of chance stays. `g` is what the first critic is too high by at most, at records that can come. -/
theorem ladder_noise [Fintype A] [Nonempty A] {κ g : ℝ} {U : ℕ → ℕ → H → ℝ} {π : ℕ → ℕ → H → A} (hκ : 1 ≤ κ) (hΦ : Top L Φ) (h : ∀ k, Fits L (after Φ U k) (U k) κ (π k)) (k : ℕ)
    (hg : ∀ n x, Comes L (π k) N h₀ n x → Φ n x - best L n x ≤ g) :
    |√(ahead L (π k) (spread L (π k) (after Φ U k)) N h₀) - √(ahead L (π k) (spread L (π k) (earn L (π k))) N h₀)| ≤ κ * (1 - 1 / κ) ^ k * g := by
  have hT : ∀ k, Top L (after Φ U k) := fun k => by
    induction k with
    | zero => exact hΦ
    | succ k ih => exact (h k).top ih
  have h0 : 0 < κ := by linarith
  have hq : 0 ≤ (1 - 1 / κ) ^ k := pow_nonneg (sub_nonneg.2 ((div_le_one h0).2 hκ)) k
  refine split_noise (hT k) fun n x hx => ?_
  have h1 := (ladder hκ hΦ h k n x).2
  have h2 := mul_le_mul_of_nonneg_left (hg n x hx) (mul_nonneg h0.le hq)
  nlinarith

/-- **The chance in the agent's own pay and moves is the spread of what it is paid in all**: the law of total variance, act by act. -/
theorem chance_is_spread : ∀ (c : ℝ) n h, odds L π (fun z => (z - c) ^ 2) n h = ahead L π (spread L π (earn L π)) n h + (earn L π n h - c) ^ 2
  | c, 0, h => by simp [odds, ahead, earn]
  | c, n + 1, h => by
    have e : ∀ o, odds L π (fun z => (L.pay h (π n h) o + z - c) ^ 2) n (L.next h (π n h) o) =
        ahead L π (spread L π (earn L π)) n (L.next h (π n h) o) + (earn L π n (L.next h (π n h) o) - (c - L.pay h (π n h) o)) ^ 2 := fun o => by
      rw [← chance_is_spread (c - L.pay h (π n h) o) n]; congr 1; funext z; ring
    have hp : price L (earn L π) n h (π n h) = 0 := by simp [price, earn]
    have hm : ∑ o, L.p h (π n h) o * draw L π (earn L π) n h o = 0 := by
      simp only [draw, mul_sub, sum_sub_distrib, one_mean]; simp [earn]
    have e2 : ∀ o, L.p h (π n h) o * (earn L π n (L.next h (π n h) o) - (c - L.pay h (π n h) o)) ^ 2 =
        L.p h (π n h) o * (draw L π (earn L π) n h o - price L (earn L π) n h (π n h)) ^ 2 - 2 * (earn L π (n + 1) h - c) * (L.p h (π n h) o * draw L π (earn L π) n h o) + L.p h (π n h) o * (earn L π (n + 1) h - c) ^ 2 := fun o => by
      rw [hp]; simp only [draw]; ring
    simp only [odds, e, mul_add, e2, sum_add_distrib, sum_sub_distrib, ← mul_sum, hm, one_mean, ahead]
    simp only [spread]; ring

/-- So it grows at most as the length of the life, times the square of what one act can change. -/
lemma chance_le {K : ℝ} (hK : ∀ n h o, |draw L π (earn L π) n h o| ≤ K) : ∀ n h, ahead L π (spread L π (earn L π)) n h ≤ n * K ^ 2
  | 0, h => by simp [ahead]
  | n + 1, h => by
    have h1 : spread L π (earn L π) n h ≤ K ^ 2 := by
      rw [← one_mean (L := L) h (π n h) (K ^ 2)]
      refine sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ?_ (L.nn _ _ _)
      rw [show price L (earn L π) n h (π n h) = 0 by simp [price, earn], sub_zero]
      have := abs_le.1 (hK n h o); exact sq_le_sq' this.1 this.2
    have h2 : ∑ o, L.p h (π n h) o * ahead L π (spread L π (earn L π)) n (L.next h (π n h) o) ≤ n * K ^ 2 := by
      rw [← one_mean (L := L) h (π n h) (n * K ^ 2)]
      exact sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (chance_le hK n _) (L.nn _ _ _)
    simp only [ahead]; push_cast; linarith

/-! ### Chance, and news of the world -/

section Bayes
open PriceOfNats (mass whole post on on_succ on_dead mass_nonneg)
variable {X Θ : Type*} [Fintype Θ] {w : Θ → World X A O} {ρ : Θ → ℝ}

lemma on_odds (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {N : ℕ} {σ : ℕ → List (Step X A) × X → A} {π : List (Step X A) → X → A} (hσ : ∀ n R x, n + 1 + R.length = N → π R x = σ n (R, x)) :
    ∀ n (F : ℝ → ℝ) R x, n + R.length = N → on w ρ π (fun _ R => F (tot Step.r R)) n R x = whole w ρ R * odds (bayes w ρ hρ hρ1) σ (fun z => F (tot Step.r R + z)) n (R, x)
  | 0, F, R, x, _ => by simp [on, World.mean, odds, whole, sum_mul]
  | n + 1, F, R, x, hN => by
    by_cases hR : 0 < whole w ρ R
    · rw [on_succ, sum_congr rfl fun s _ => on_odds hρ hρ1 hσ n F (s :: R) s.y (by rw [List.length_cons]; omega)]
      have e : ∀ s : Step X A, whole w ρ (s :: R) * odds (bayes w ρ hρ hρ1) σ (fun z => F (tot Step.r (s :: R) + z)) n (s :: R, s.y) =
          ∑ θ, mass w ρ (s :: R) θ * odds (bayes w ρ hρ hρ1) σ (fun z => F (tot Step.r (s :: R) + z)) n (s :: R, s.y) := fun s => by rw [whole, sum_mul]
      simp only [e]
      rw [← PriceOfNats.split x (π R x) R fun _ s => odds (bayes w ρ hρ hρ1) σ (fun z => F (tot Step.r (s :: R) + z)) n (s :: R, s.y), odds, ← hσ n R x (by omega), Fintype.sum_prod_type, mul_sum]
      refine sum_congr rfl fun θ _ => ?_
      rw [← PriceOfNats.whole_post hρ, mul_assoc, mul_sum (s := univ) (a := post w ρ R θ)]
      refine congrArg _ (sum_congr rfl fun o _ => ?_)
      have e3 : (fun z => F (tot Step.r ((w θ).step x (π R x) o :: R) + z)) = fun z => F (tot Step.r R + (((w θ).step x (π R x) o).r + z)) := by funext z; rw [tot_cons]; congr 1; ring
      rw [e3]
      simp only [bayes, hR, ite_true]; ring
    · rw [on_dead hρ hR, show whole w ρ R = 0 from le_antisymm (not_lt.1 hR) (sum_nonneg fun θ _ => mass_nonneg hρ θ R), zero_mul]

/-- **With a posterior for the chances, that part is two**: the spread of pay within each world, and the spread between the worlds of what the agent is paid there. The second isn't chance in any world; it is what the record tells, and may be as large as `N² / 4` for pay from 0 to 1. -/
theorem chance_or_news (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {σ : ℕ → List (Step X A) × X → A} (N : ℕ) (x₀ : X) {π : List (Step X A) → X → A} (hσ : ∀ n R x, n + 1 + R.length = N → π R x = σ n (R, x))
    {m : Θ → ℝ} (hm : ∀ θ, (w θ).mean π (tot Step.r) N [] x₀ = m θ) :
    ahead (bayes w ρ hρ hρ1) σ (spread (bayes w ρ hρ hρ1) σ (earn (bayes w ρ hρ hρ1) σ)) N ([], x₀) =
      ∑ θ, ρ θ * (w θ).mean π (fun R => (tot Step.r R - m θ) ^ 2) N [] x₀ + ∑ θ, ρ θ * (m θ - ∑ θ, ρ θ * m θ) ^ 2 := by
  have h1 := chance_is_spread (L := bayes w ρ hρ hρ1) (π := σ) (∑ θ, ρ θ * m θ) N ([], x₀)
  have h2 := on_odds (w := w) (σ := σ) (π := π) hρ hρ1 hσ N (fun z => (z - ∑ θ, ρ θ * m θ) ^ 2) [] x₀ (by simp)
  have h3 : earn (bayes w ρ hρ hρ1) σ N ([], x₀) = ∑ θ, ρ θ * m θ := by
    rw [← paid_eq hρ hρ1 x₀ hσ]; exact sum_congr rfl fun θ _ => by rw [← hm]
  have h4 : ∀ θ, (w θ).mean π (fun R => (tot Step.r R - ∑ θ, ρ θ * m θ) ^ 2) N [] x₀ = (w θ).mean π (fun R => (tot Step.r R - m θ) ^ 2) N [] x₀ + (m θ - ∑ θ, ρ θ * m θ) ^ 2 := fun θ => by
    set b := ∑ θ, ρ θ * m θ
    have e : (fun R : List (Step X A) => (tot Step.r R - b) ^ 2) = fun R => (tot Step.r R - m θ) ^ 2 + (2 * (m θ - b) * tot Step.r R + ((m θ - b) ^ 2 - 2 * (m θ - b) * m θ)) := by funext R; ring
    rw [e, mean_add, mean_add (F := fun R => 2 * (m θ - b) * tot Step.r R), mean_mul, mean_const, hm]; ring
  simp only [on, mass, whole, hρ1, one_mul, tot_nil, zero_add, h4, mul_add, sum_add_distrib] at h2
  rw [h3, sub_self] at h1
  linarith

/-- Two worlds, one pays 1 at each act and the other nothing. -/
def twins (θ : Bool) : World Unit Unit Unit where
  p _ _ _ := 1
  pay _ _ _ := if θ then 1 else 0
  next _ _ _ := ()
  pos _ _ _ := zero_le_one
  one _ _ := by simp

/-- **News alone goes as the square of the length**: no chance in either world, and `N² / 4` all the same, met at the first act. -/
theorem news_alone (N : ℕ) : ahead (bayes twins (fun _ => 1 / 2) (fun _ => by norm_num) (by norm_num)) (fun _ _ => ()) (spread (bayes twins (fun _ => 1 / 2) (fun _ => by norm_num) (by norm_num)) (fun _ _ => ()) (earn (bayes twins (fun _ => 1 / 2) (fun _ => by norm_num) (by norm_num)) fun _ _ => ())) N ([], ()) = (N : ℝ) ^ 2 / 4 := by
  have h : ∀ (θ : Bool) (F : ℝ → ℝ) n R, (twins θ).mean (fun _ _ => ()) (fun R => F (tot Step.r R)) n R () = F (tot Step.r R + n * (if θ then 1 else 0)) := fun θ F n => by
    induction n with
    | zero => intro R; simp [World.mean]
    | succ n ih =>
      intro R
      simp only [World.mean, twins, World.step, univ_unique, sum_singleton, one_mul] at ih ⊢
      rw [ih, tot_cons]; congr 1; push_cast; ring
  rw [chance_or_news (w := twins) (fun _ => by norm_num) (by norm_num) N () (π := fun _ _ => ()) (fun _ _ _ _ => rfl) (m := fun θ => N * (if θ then 1 else 0)) fun θ => by simpa using h θ id N []]
  have h2 : ∀ (θ : Bool) (c : ℝ), (twins θ).mean (fun _ _ => ()) (fun R => (tot Step.r R - c) ^ 2) N [] () = (N * (if θ then 1 else 0) - c) ^ 2 := fun θ c => by simpa using h θ (fun z => (z - c) ^ 2) N []
  simp only [h2, Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]
  ring
end Bayes

/-! ### A piece fitted from the one life -/

section Piece
variable {k : Type*} [Fintype k] [DecidableEq k]

/-- What a piece `φ · M` is off by on the equation at a record. -/
lemma miss_eq {φ : ℕ × H → k → ℝ} (M : k → ℝ) (n h) : miss (own L π (draw L π Φ)) φ M (n + 1, h) = price L Φ n h (π n h) - drop L (fun n h => φ (n, h) ⬝ᵥ M) n h (π n h) := by
  simp only [miss, slip, World.step, own, draw, price, drop, Nat.add_sub_cancel, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, one_mean]; ring

/-- **A piece learned from its own word, by the plain write, from the draws of one life.** What finding the weights costs, `B |W|²`, hides a length where one act can tell much (`UntilWrongCourse.weights_hold`); twice the chance in the agent's own pay and moves comes back.
The critic `Φ` falls out of the noise: it may be as high as it likes. `B` bounds the squared change of features at an act. -/
theorem piece_from_life {φ : ℕ × H → k → ℝ} {W : k → ℝ} (hW : ∀ n h, Comes L π N h₀ n h → Φ n h - earn L π n h = φ (n, h) ⬝ᵥ W) {B : ℝ} (hB0 : 0 < B)
    (hB : ∀ n h o, (φ (n + 1, h) - φ (n, L.next h (π n h) o)) ⬝ᵥ (φ (n + 1, h) - φ (n, L.next h (π n h) o)) ≤ B) :
    run (own L π (draw L π Φ)) (along fun R s => miss (own L π (draw L π Φ)) φ (critic φ (1 / (2 * B)) R) s.x ^ 2) N (N, h₀) ≤ 4 * B * (W ⬝ᵥ W) + 2 * ahead L π (spread L π (earn L π)) N h₀ := by
  have h1 := critic_le (w := own L π (draw L π Φ)) (U := fun x => Φ x.1 x.2 - earn L π x.1 x.2) (Can := fun x => Comes L π N h₀ x.1 x.2) (x₀ := (N, h₀)) .start comes_on (φ := φ) (W := W) (fun x hx => hW x.1 x.2 hx) hB0
    (fun ⟨n, h⟩ o _ _ => by
      rcases n with _ | n
      · simp [own, hB0.le]
      · exact hB n h o) N
  have h2 := run_ahead (L := L) (π := π) (c := draw L π Φ) (g := fun s => jump (fun x : ℕ × H => Φ x.1 x.2 - earn L π x.1 x.2) s ^ 2) (f := spread L π (earn L π)) (fun n h => by
    refine sum_congr rfl fun o _ => ?_
    rw [show price L (earn L π) n h (π n h) = 0 by simp [price, earn]]
    simp only [jump, World.step, own, draw]; ring) N [] h₀
  simp only [noise, run] at h1 h2 ⊢
  rw [h2] at h1
  simpa [along] using h1

omit [Fintype O] [DecidableEq k] [Fintype k] in
lemma along_abs {X A : Type*} {f : List (Step X A) → Step X A → ℝ} {a : ℝ} (ha : 0 < a) : ∀ R, along (fun R s => |f R s|) R ≤ 1 / (2 * a) * along (fun R s => f R s ^ 2) R + a / 2 * R.length
  | [] => by simp [along]
  | s :: R => by
    have h1 := along_abs (f := f) ha R
    have h2 : |f R s| ≤ 1 / (2 * a) * f R s ^ 2 + a / 2 := by
      have h3 : 0 ≤ (|f R s| - a) ^ 2 / (2 * a) := by positivity
      have h4 : (|f R s| - a) ^ 2 / (2 * a) = 1 / (2 * a) * f R s ^ 2 - |f R s| + a / 2 := by rw [← sq_abs (f R s)]; field_simp; ring
      linarith
    simp only [along, List.length_cons]; push_cast; linarith

/-- From squares to sizes (Cauchy): what a piece is off by in all, over `N` acts. -/
lemma sizes_le {X O : Type*} [Fintype O] {w : World X Unit O} {f : List (Step X Unit) → Step X Unit → ℝ} {E : ℝ} {N : ℕ} {x₀ : X} (hE : run w (along fun R s => f R s ^ 2) N x₀ ≤ E) : run w (along fun R s => |f R s|) N x₀ ≤ √(N * E) := by
  have key : ∀ a, 0 < a → run w (along fun R s => |f R s|) N x₀ ≤ 1 / (2 * a) * E + a / 2 * N := fun a ha => by
    have h1 := mean_le (w := w) (π := fun _ _ => ()) (x₀ := x₀) (F := along fun R s => |f R s|) (G := fun R => 1 / (2 * a) * along (fun R s => f R s ^ 2) R + a / 2 * N) N (fun R x hR _ => by rw [← hR]; exact along_abs ha R) N [] x₀ (by simp) rfl
    rw [mean_add, mean_mul, mean_const] at h1
    have := mul_le_mul_of_nonneg_left hE (by positivity : 0 ≤ 1 / (2 * a))
    simp only [run] at this ⊢; linarith
  have hE0 : 0 ≤ E := (by
    have h1 := mean_le (w := w) (π := fun _ _ => ()) (x₀ := x₀) (F := fun _ => 0) (G := along fun R s => f R s ^ 2) N (fun R x _ _ => SecondHead.along_nonneg (fun _ _ => sq_nonneg _) R) N [] x₀ (by simp) rfl
    rwa [mean_const] at h1 : (0 : ℝ) ≤ run w (along fun R s => f R s ^ 2) N x₀).trans hE
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp [run, World.mean, along]
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  refine le_of_forall_pos_le_add fun ε hε => ?_
  have h2 := key (√(E / N) + ε / N) (by positivity)
  set r := √(E / N) with hr
  have hr2 : r ^ 2 = E / N := Real.sq_sqrt (by positivity)
  have hs : √(N * E) = N * r := by
    rw [show (N : ℝ) * E = (N * r) ^ 2 by rw [mul_pow, hr2]; field_simp]; exact Real.sqrt_sq (by positivity)
  have hE' : E = N * r ^ 2 := by rw [hr2]; field_simp
  have h3 : 1 / (2 * (r + ε / N)) * E ≤ N * (r + ε / N) / 2 := by
    have h4 : r ^ 2 ≤ (r + ε / N) ^ 2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) (by linarith [div_pos hε hN']) 2
    rw [hE', div_mul_eq_mul_div, one_mul, div_le_iff₀ (by positivity)]
    nlinarith
  have h5 : (N : ℝ) * (ε / N) = ε := by field_simp
  rw [hs]; nlinarith

/-- A claim that says nothing, so that the target of `BamdpKalmanHead`'s filter is what the chain pays. -/
def blank (X : Type*) : Claims X Unit Unit := ⟨fun _ _ _ => 0, fun _ => 0, fun _ _ => (), fun _ _ _ => le_rfl⟩

/-- **The filter instead, on the price itself**: if the mean price of the agent's acts is linear in features, it is learned over the whole life up to `d log N` times the squared size of a draw, not `N` times.
If a piece is `φ · W`, its price is `W` along the MEAN change of `φ` over the act, so such features ask for the chances. The plain write above sees one draw of that change and needs none. -/
theorem price_from_life [Nonempty k] {f : ℕ × H → k → ℝ} {V : k → ℝ} (h0 : ∀ h, f (0, h) = 0) (hV : ∀ n h, price L Φ n h (π n h) = f (n + 1, h) ⬝ᵥ V) {B Y v : ℝ} (hv : 0 < v) (hB0 : 0 ≤ B) (hB : ∀ x, f x ⬝ᵥ f x ≤ B)
    (hY0 : 0 ≤ Y) (hY : ∀ n h o, |draw L π Φ n h o| ≤ Y) :
    run (own L π (draw L π Φ)) (SecondHead.missSq (own L π (draw L π Φ)) (blank _) (SecondHead.kalman (blank _) (fun x _ => f x) v Y) ()) N (N, h₀) ≤
      v * (V ⬝ᵥ V) + 4 * Y ^ 2 * (Fintype.card k * Real.log (1 + N * B / (Fintype.card k * v))) := by
  set w := own L π (draw L π Φ) with hw
  set g := SecondHead.kalman (blank (ℕ × H)) (fun x _ => f x) v Y with hg
  set E := v * (V ⬝ᵥ V) + 4 * Y ^ 2 * (Fintype.card k * Real.log (1 + N * B / (Fintype.card k * v))) with hE
  have ht : ∀ x o, (blank (ℕ × H)).target () (w.step x () o) = w.pay x () o := fun x o => by simp [Claims.target, Claims.v, blank, World.step]
  have hmid : ∀ x a, mid w (blank (ℕ × H)) () x a = f x ⬝ᵥ V := fun ⟨n, h⟩ a => by
    simp only [mid]
    rw [sum_congr rfl fun o _ => by rw [show a = () from rfl, ht]]
    rcases n with _ | n
    · simp [hw, own, h0]
    · rw [← hV]; simp only [hw, own, draw, price, Nat.add_sub_cancel, mul_sub, sum_sub_distrib, one_mean]
  have hl : ∀ R : List (Step (ℕ × H) Unit), R.length ≤ N → SecondHead.Made w R → SecondHead.headSq (blank _) g () R ≤ SecondHead.luckSq w (blank _) () R + E := fun R hR hm =>
    SecondHead.learns (w := w) (c := blank _) (i := ()) (f := fun x _ => f x) hv hB0 (fun x _ => hB x) (fun x a o => by
      rw [show a = () from rfl, ht]
      rcases x with ⟨_ | n, h⟩
      · simpa [hw, own] using hY0
      · exact hY n h o) hmid hR hm
  have hz : ∀ n R x, w.mean (fun _ _ => ()) (SecondHead.missLuck w (blank _) g ()) n R x = SecondHead.missLuck w (blank _) g () R := by
    intro n
    induction n with
    | zero => exact fun _ _ => rfl
    | succ n ih =>
      intro R x
      have e : ∀ o, w.p x () o * SecondHead.missLuck w (blank _) g () (w.step x () o :: R) = 2 * (g () R x () - mid w (blank _) () x ()) * (w.p x () o * luck w (blank _) () (w.step x () o)) + w.p x () o * SecondHead.missLuck w (blank _) g () R := fun o => by
        simp only [SecondHead.missLuck, along, SecondHead.miss, World.step]; ring
      simp only [World.mean, ih, e, sum_add_distrib, ← mul_sum, SecondHead.luck_mean, avg_const]; ring
  have h1 := mean_le (w := w) (π := fun _ _ => ()) (x₀ := (N, h₀)) (F := SecondHead.missSq w (blank _) g ()) (G := fun R => -1 * SecondHead.missLuck w (blank _) g () R + E) N (fun R x hR hm => by
    have h2 := hl R hR.le (SecondHead.made_of_lived R x hm)
    rw [SecondHead.head_eq (w := w)] at h2; linarith) N [] (N, h₀) (by simp) rfl
  rw [mean_add, mean_mul, hz, mean_const] at h1
  simpa [run, SecondHead.missLuck, along] using h1
end Piece

/-! ### A rung that fits but for something added -/

/-- `Fits`, but for `e` at the acts taken, and with `Z` for what the piece takes off too much at others: `Z` falls at each act by at least that. -/
structure Nearly (L : Life H A O) (Φ U Z e : ℕ → H → ℝ) (κ : ℝ) (π : ℕ → H → A) : Prop where
  last : ∀ h, U 0 h = 0
  last' : ∀ h, Z 0 h = 0
  nn : ∀ n h, 0 ≤ e n h
  below : ∀ n h a, drop L U n h a ≤ price L Φ n h a + drop L Z n h a
  pays : ∀ n h, price L Φ n h (π n h) ≤ κ * drop L U n h (π n h) + e n h

variable {U Z e : ℕ → H → ℝ} {κ : ℝ}

/-- What is added at each act comes back added up along the life. -/
lemma earn_ge' (h0 : ∀ x, Φ 0 x = 0) (h : Nearly L Φ U Z e κ π) : ∀ n x, Φ n x - κ * U n x - ahead L π e n x ≤ earn L π n x
  | 0, x => by simp [h0, h.last, earn, ahead]
  | n + 1, x => by
    have h1 := h.pays n x
    have h2 : ∑ o, L.p x (π n x) o * (L.pay x (π n x) o + (Φ n (L.next x (π n x) o) - κ * U n (L.next x (π n x) o) - ahead L π e n (L.next x (π n x) o))) ≤ earn L π (n + 1) x :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (earn_ge' h0 h n _)) (L.nn _ _ _)
    have h3 : ∑ o, L.p x (π n x) o * (L.pay x (π n x) o + (Φ n (L.next x (π n x) o) - κ * U n (L.next x (π n x) o) - ahead L π e n (L.next x (π n x) o))) =
        ∑ o, L.p x (π n x) o * (L.pay x (π n x) o + Φ n (L.next x (π n x) o)) - κ * ∑ o, L.p x (π n x) o * U n (L.next x (π n x) o) - ∑ o, L.p x (π n x) o * ahead L π e n (L.next x (π n x) o) := by
      rw [mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]; exact sum_congr rfl fun o _ => by ring
    unfold price drop at h1; simp only [ahead]; linarith

lemma Nearly.top (hΦ : Top L Φ) (h : Nearly L Φ U Z e κ π) : Top L fun n x => Φ n x - U n x + Z n x := by
  refine ⟨fun x => by simp [hΦ.1, h.last, h.last'], fun n x a => ?_⟩
  have h1 := h.below n x a
  have e1 : ∑ o, L.p x a o * (L.pay x a o + (Φ n (L.next x a o) - U n (L.next x a o) + Z n (L.next x a o))) = ∑ o, L.p x a o * (L.pay x a o + Φ n (L.next x a o)) - ∑ o, L.p x a o * U n (L.next x a o) + ∑ o, L.p x a o * Z n (L.next x a o) := by
    rw [← sum_sub_distrib, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
  simp only [price, drop] at h1 ⊢; rw [e1]; linarith

/-- The critic after `k` such pieces, lifted each time by what the piece may have taken off too much. -/
def lifted (Φ : ℕ → H → ℝ) (U Z : ℕ → ℕ → H → ℝ) : ℕ → ℕ → H → ℝ
  | 0 => Φ
  | k + 1 => fun n x => lifted Φ U Z k n x - U k n x + Z k n x

/-- **The ladder with something added at each rung.** The first critic's height still goes as `(1 - 1/κ)^k`. What is added doesn't pile up over the rungs, but doesn't shrink with them: a floor of what ONE rung is off by, added up along the life (`b`). -/
theorem ladder_nearly [Fintype A] [Nonempty A] {U Z e : ℕ → ℕ → H → ℝ} {π : ℕ → ℕ → H → A} (hκ : 1 ≤ κ) (hΦ : Top L Φ) (h : ∀ k, Nearly L (lifted Φ U Z k) (U k) (Z k) (e k) κ (π k)) {b : ℝ} (n : ℕ) (x : H)
    (hb : ∀ k, Z k n x + ahead L (π k) (e k) n x ≤ b) (hZ : ∀ k, 0 ≤ Z k n x) (k : ℕ) :
    best L n x ≤ lifted Φ U Z k n x ∧ lifted Φ U Z k n x - best L n x ≤ (1 - 1 / κ) ^ k * (Φ n x - best L n x) + κ * b ∧
      best L n x - earn L (π k) n x ≤ (κ - 1) * ((1 - 1 / κ) ^ k * (Φ n x - best L n x)) + κ ^ 2 * b := by
  have h0 : 0 < κ := by linarith
  have hT : ∀ k, Top L (lifted Φ U Z k) := fun k => by
    induction k with
    | zero => exact hΦ
    | succ k ih => exact (h k).top ih
  have hq : 0 ≤ 1 - 1 / κ := sub_nonneg.2 ((div_le_one h0).2 hκ)
  have hE : ∀ k, 0 ≤ ahead L (π k) (e k) n x := fun k => ahead_nonneg (h k).nn n x
  have hge : ∀ k, lifted Φ U Z k n x - κ * U k n x - ahead L (π k) (e k) n x ≤ earn L (π k) n x := fun k => earn_ge' (hT k).1 (h k) n x
  have hle : ∀ k, best L n x ≤ lifted Φ U Z k n x - U k n x + Z k n x := fun k => best_le (hT (k + 1)) n x
  have hb0 : 0 ≤ b := by linarith [hb 0, hZ 0, hE 0]
  have hk : lifted Φ U Z k n x - best L n x ≤ (1 - 1 / κ) ^ k * (Φ n x - best L n x) + κ * b := by
    induction k with
    | zero => simp only [lifted, pow_zero, one_mul]; nlinarith
    | succ k ih =>
      have h1 : (lifted Φ U Z k n x - best L n x - ahead L (π k) (e k) n x) / κ ≤ U k n x := (div_le_iff₀ h0).2 (by linarith [hge k, earn_le (best_top (L := L)) (π k) n x])
      have h2 : ahead L (π k) (e k) n x / κ ≤ ahead L (π k) (e k) n x := div_le_self (hE k) hκ
      have h3 := mul_le_mul_of_nonneg_left ih hq
      have h4 : (1 - 1 / κ) * (κ * b) = κ * b - b := by field_simp
      have h5 : (lifted Φ U Z k n x - best L n x - ahead L (π k) (e k) n x) / κ = 1 / κ * (lifted Φ U Z k n x - best L n x) - ahead L (π k) (e k) n x / κ := by ring
      have h6 := hb k
      rw [pow_succ', mul_assoc]; simp only [lifted]
      rw [mul_add, h4] at h3
      linarith
  refine ⟨best_le (hT k) n x, hk, ?_⟩
  have h1 : best L n x - earn L (π k) n x ≤ (κ - 1) * U k n x + b := by linarith [hle k, hge k, hb k]
  have h2 : U k n x ≤ (1 - 1 / κ) ^ k * (Φ n x - best L n x) + κ * b + b := by linarith [hle k, hb k, hE k]
  nlinarith [mul_le_mul_of_nonneg_left h2 (sub_nonneg.2 hκ)]

/-- A piece that is off by `ε` at most at every act, either way: `b = 2 n ε`. -/
lemma nearly_of {ε : ℝ} (hε : 0 ≤ ε) (h0 : ∀ h, U 0 h = 0) (h1 : ∀ n h a, drop L U n h a ≤ price L Φ n h a + ε) (h2 : ∀ n h, price L Φ n h (π n h) ≤ κ * drop L U n h (π n h) + ε) :
    Nearly L Φ U (fun n _ => n * ε) (fun _ _ => ε) κ π ∧ ∀ (n : ℕ) x, (n : ℝ) * ε + ahead L π (fun _ _ => ε) n x = 2 * n * ε := by
  refine ⟨⟨h0, fun _ => by simp, fun _ _ => hε, fun n h a => ?_, h2⟩, fun n x => ?_⟩
  · have : drop L (fun n (_ : H) => (n : ℝ) * ε) n h a = ε := by simp only [drop, one_mean]; push_cast; ring
    rw [this]; exact h1 n h a
  · have : ∀ n x, ahead L π (fun _ _ => ε) n x = n * ε := fun n => by
      induction n with
      | zero => intro x; simp [ahead]
      | succ n ih => intro x; simp only [ahead, ih, one_mean]; push_cast; ring
    rw [this]; ring
end Draws

/-! ### The plain write's error does come back with the length -/

section Flip
open Ladder

/-- A fair coin at each act, for pay 1 or 0. Nothing to choose, nothing to know. -/
noncomputable def flip : Life Unit Unit Bool where
  p _ _ _ := 1 / 2
  next _ _ _ := ()
  pay _ _ o := if o then 1 else 0
  nn _ _ _ := by norm_num
  one _ _ := by norm_num

lemma flip_earn : ∀ n x, earn flip (fun _ _ => ()) n x = n / 2
  | 0, _ => by simp [earn]
  | n + 1, x => by
    rw [earn, sum_congr rfl fun o _ => by rw [flip_earn n]]
    simp only [Fintype.sum_bool, flip]; push_cast; norm_num; ring

/-- Its chance over a life is a quarter an act, for whatever critic. -/
lemma flip_chance : ∀ n x, ahead flip (fun _ _ => ()) (spread flip (fun _ _ => ()) (earn flip fun _ _ => ())) n x = n / 4
  | 0, _ => by simp [ahead]
  | n + 1, x => by
    have h : spread flip (fun _ _ => ()) (earn flip fun _ _ => ()) n x = 1 / 4 := by
      simp only [spread, draw, price, flip_earn]; simp only [Fintype.sum_bool, flip]; push_cast; norm_num; ring_nf
    rw [ahead, h, sum_congr rfl fun o _ => by rw [flip_chance n]]
    simp only [Fintype.sum_bool, flip]; push_cast; ring

/-- **The write of `piece_from_life`, one weight, the truth within its reach** (critic: 1 an act; the piece is half the acts left): it is off by a quarter of the chance in the targets at every act but the first, however long the life. -/
theorem comes_back (N : ℕ) : (N : ℝ) / 16 ≤
    run (own flip (fun _ _ => ()) (draw flip (fun _ _ => ()) fun n _ => n)) (along fun R s => miss (own flip (fun _ _ => ()) (draw flip (fun _ _ => ()) fun n _ => n)) (fun x (_ : Unit) => (x.1 : ℝ)) (critic (fun x (_ : Unit) => (x.1 : ℝ)) (1 / 2) R) s.x ^ 2) (N + 1) (N + 1, ()) := by
  set w := own flip (fun _ _ => ()) (draw flip (fun _ _ => ()) fun n _ => n) with hw
  set φ : ℕ × Unit → Unit → ℝ := fun x _ => (x.1 : ℝ) with hφ
  have hm : ∀ (M : Unit → ℝ) n h, miss w φ M (n + 1, h) = 1 / 2 - M () := fun M n h => by
    simp only [miss, slip, hw, hφ, own, draw, World.step, flip, Fintype.sum_bool, dotProduct, univ_unique, sum_singleton]; push_cast; norm_num; ring
  have key : ∀ n (R : List (Step (ℕ × Unit) Unit)) h, along (fun R s => miss w φ (critic φ (1 / 2) R) s.x ^ 2) R + (critic φ (1 / 2) R () - 1 / 2) ^ 2 + n / 16 ≤
      w.mean (fun _ _ => ()) (along fun R s => miss w φ (critic φ (1 / 2) R) s.x ^ 2) (n + 1) R (n + 1, h) := by
    intro n
    induction n with
    | zero =>
      intro R h
      have e : ∀ o, along (fun R s => miss w φ (critic φ (1 / 2) R) s.x ^ 2) (w.step (0 + 1, h) () o :: R) = along (fun R s => miss w φ (critic φ (1 / 2) R) s.x ^ 2) R + (critic φ (1 / 2) R () - 1 / 2) ^ 2 := fun o => by
        simp only [along, World.step, hm]; ring
      simp only [World.mean, e, avg_const]; simp
    | succ n ih =>
      intro R h
      rw [World.mean]
      have e : ∀ o, w.p (n + 1 + 1, h) () o * (along (fun R s => miss w φ (critic φ (1 / 2) R) s.x ^ 2) (w.step (n + 1 + 1, h) () o :: R) + (critic φ (1 / 2) (w.step (n + 1 + 1, h) () o :: R) () - 1 / 2) ^ 2 + n / 16) =
          1 / 2 * (along (fun R s => miss w φ (critic φ (1 / 2) R) s.x ^ 2) R + (critic φ (1 / 2) R () - 1 / 2) ^ 2 + ((critic φ (1 / 2) R () - 1 / 2) / 2 + (1 / 4 - (if o then 1 else 0) / 2)) ^ 2 + n / 16) := fun o => by
        have h1 : critic φ (1 / 2) (w.step (n + 1 + 1, h) () o :: R) () = critic φ (1 / 2) R () + 1 / 2 * (1 - (if o then 1 else 0) - critic φ (1 / 2) R ()) := by
          simp only [critic, slip, World.step, hw, hφ, own, draw, flip, dotProduct, univ_unique, sum_singleton, Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]; push_cast; ring
        rw [h1]; simp only [along, World.step, hm]
        rw [show w.p (n + 1 + 1, h) () o = 1 / 2 from rfl]; ring
      refine le_trans ?_ (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (ih (w.step (n + 1 + 1, h) () o :: R) ()) (w.pos _ _ _))
      simp only [e, Fintype.sum_bool, ite_true]
      push_cast; norm_num
      nlinarith [sq_nonneg (critic φ (1 / 2) R () - 1 / 2)]
  have h1 := key N [] ()
  simp only [run]
  refine le_trans ?_ h1
  simp only [along]; nlinarith [sq_nonneg (critic φ (1 / 2) [] () - 1 / 2)]
end Flip

/-! ### What chance must cost: `d` things to find out, one after the other -/

section Blocks

/-- The mean over the first `k` coins, thrown fairly. -/
noncomputable def ave : ℕ → ((ℕ → Bool) → ℝ) → (ℕ → Bool) → ℝ
  | 0, f, θ => f θ
  | k + 1, f, θ => (ave k f (Function.update θ k true) + ave k f (Function.update θ k false)) / 2

lemma ave_congr {f g : (ℕ → Bool) → ℝ} : ∀ k θ, (∀ θ', (∀ j, k ≤ j → θ' j = θ j) → f θ' = g θ') → ave k f θ = ave k g θ
  | 0, θ, h => h θ fun _ _ => rfl
  | k + 1, θ, h => by
    have : ∀ b, ave k f (Function.update θ k b) = ave k g (Function.update θ k b) := fun b => ave_congr k _ fun θ' h' => h θ' fun j hj => by
      rw [h' j (by omega), Function.update_of_ne (by omega)]
    simp only [ave, this]

lemma ave_lin (f g : (ℕ → Bool) → ℝ) (a b : ℝ) : ∀ k θ, ave k (fun θ => a * f θ + b * g θ) θ = a * ave k f θ + b * ave k g θ
  | 0, _ => rfl
  | k + 1, θ => by simp only [ave, ave_lin f g a b k]; ring

lemma ave_const (c : ℝ) : ∀ k θ, ave k (fun _ => c) θ = c
  | 0, _ => rfl
  | k + 1, θ => by simp only [ave, ave_const c k]; ring

variable (m : ℕ) (e : ℝ)

/-- The state is the acts left, so the agent sees which coin counts: one for each `m` acts. The act that calls it pays 1 with chance `1/2 + e`, the other with chance `1/2 - e`. -/
noncomputable def coins (h0 : 0 ≤ e) (h1 : e ≤ 1 / 2) (θ : ℕ → Bool) : World ℕ Bool Bool where
  p x a o := if a = θ ((x - 1) / m) then (if o then 1 / 2 + e else 1 / 2 - e) else (if o then 1 / 2 - e else 1 / 2 + e)
  pay _ _ o := if o then 1 else 0
  next x _ _ := x - 1
  pos x a o := by split_ifs <;> linarith
  one x a := by by_cases h : a = θ ((x - 1) / m) <;> simp [h] <;> ring

/-- How long the two sides of one coin stay alike, added up over `n` acts. -/
noncomputable def same : ℕ → ℝ
  | 0 => 0
  | n + 1 => 1 + (1 - 4 * e ^ 2) * same n

lemma same_nonneg (h : 4 * e ^ 2 ≤ 1) : ∀ n, 0 ≤ same e n
  | 0 => le_rfl
  | n + 1 => by have := mul_nonneg (by linarith : 0 ≤ 1 - 4 * e ^ 2) (same_nonneg h n); simp only [same]; linarith

lemma same_ge (h : 4 * e ^ 2 ≤ 1) : ∀ n : ℕ, n * (1 - 4 * e ^ 2 * n) ≤ same e n
  | 0 => by simp [same]
  | n + 1 => by
    have := mul_le_mul_of_nonneg_left (same_ge h n) (by linarith : 0 ≤ 1 - 4 * e ^ 2)
    simp only [same]; push_cast
    nlinarith [sq_nonneg (4 * e ^ 2 * n), sq_nonneg e, mul_nonneg (sq_nonneg e) (Nat.cast_nonneg (α := ℝ) n)]

/-- One act leaves the two sides this much alike. -/
lemma alike {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (h0 : 0 ≤ e) (h1 : e < 1 / 2) :
    (1 - 4 * e ^ 2) * (p * q / (p + q)) ≤ p * (1 / 2 + e) * (q * (1 / 2 - e)) / (p * (1 / 2 + e) + q * (1 / 2 - e)) + p * (1 / 2 - e) * (q * (1 / 2 + e)) / (p * (1 / 2 - e) + q * (1 / 2 + e)) := by
  have a1 : 0 < 1 / 2 - e := by linarith
  have a2 : 0 < 1 / 2 + e := by linarith
  have d1 : 0 < p * (1 / 2 + e) + q * (1 / 2 - e) := by positivity
  have d2 : 0 < p * (1 / 2 - e) + q * (1 / 2 + e) := by positivity
  have key : 4 / (p + q) ≤ 1 / (p * (1 / 2 + e) + q * (1 / 2 - e)) + 1 / (p * (1 / 2 - e) + q * (1 / 2 + e)) := by
    rw [div_add_div _ _ d1.ne' d2.ne', div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_nonneg (add_pos hp hq).le (sq_nonneg (e * (p - q)))]
  have hk : 0 ≤ p * q * ((1 / 2 + e) * (1 / 2 - e)) := by positivity
  have := mul_le_mul_of_nonneg_left key hk
  calc _ = p * q * ((1 / 2 + e) * (1 / 2 - e)) * (4 / (p + q)) := by ring
    _ ≤ _ := this
    _ = _ := by ring

variable {m e}

/-- One coin, while the later ones are still to come. `T`: what each of those costs. -/
lemma one_coin (hm : 0 < m) (h0 : 0 ≤ e) (h1 : e < 1 / 2) (π : List (Step ℕ Bool) → ℕ → Bool) (k : ℕ) {T : ℝ}
    (hk : ∀ R θ, ave k (fun θ => (coins m e h0 h1.le θ).mean π (tot Step.r) (k * m) R (k * m)) θ ≤ tot Step.r R + (k * m : ℕ) * (1 / 2 + e) - 2 * e * T) :
    ∀ i, i ≤ m → ∀ R θ (p q : ℝ), 0 < p → 0 < q →
      p * ave k (fun θ => (coins m e h0 h1.le θ).mean π (tot Step.r) (k * m + i) R (k * m + i)) (Function.update θ k true) + q * ave k (fun θ => (coins m e h0 h1.le θ).mean π (tot Step.r) (k * m + i) R (k * m + i)) (Function.update θ k false)
        ≤ (p + q) * (tot Step.r R + (k * m + i : ℕ) * (1 / 2 + e) - 2 * e * T) - 2 * e * (p * q / (p + q)) * same e i
  | 0, _, R, θ, p, q, hp, hq => by
    have i1 := mul_le_mul_of_nonneg_left (hk R (Function.update θ k true)) hp.le
    have i2 := mul_le_mul_of_nonneg_left (hk R (Function.update θ k false)) hq.le
    simp only [add_zero, same, mul_zero, sub_zero] at i1 i2 ⊢; linarith
  | i + 1, hi, R, θ, p, q, hp, hq => by
    have a1 : 0 < 1 / 2 - e := by linarith
    have a2 : 0 < 1 / 2 + e := by linarith
    have hs := same_nonneg e (by nlinarith) i
    have hH1 : p * q / (p + q) ≤ q := by rw [div_le_iff₀ (by positivity)]; nlinarith
    have hH2 : p * q / (p + q) ≤ p := by rw [div_le_iff₀ (by positivity)]; nlinarith
    have hc : (k * m + (i + 1) - 1) / m = k := by
      rw [show k * m + (i + 1) - 1 = i + k * m by omega, Nat.add_mul_div_right _ _ hm, Nat.div_eq_of_lt (by omega), zero_add]
    set a := π R (k * m + (i + 1)) with ha
    set s1 : Step ℕ Bool := ⟨k * m + (i + 1), a, 1, k * m + i⟩ with hs1
    set s0 : Step ℕ Bool := ⟨k * m + (i + 1), a, 0, k * m + i⟩ with hs0
    set V := fun R θ => (coins m e h0 h1.le θ).mean π (tot Step.r) (k * m + i) R (k * m + i) with hV
    have hstep : ∀ b, ave k (fun θ => (coins m e h0 h1.le θ).mean π (tot Step.r) (k * m + (i + 1)) R (k * m + (i + 1))) (Function.update θ k b) =
        (if a = b then 1 / 2 + e else 1 / 2 - e) * ave k (V (s1 :: R)) (Function.update θ k b) + (if a = b then 1 / 2 - e else 1 / 2 + e) * ave k (V (s0 :: R)) (Function.update θ k b) := fun b => by
      rw [← ave_lin]
      refine ave_congr k _ fun θ' h' => ?_
      have hb : θ' k = b := by rw [h' k le_rfl, Function.update_self]
      rw [show k * m + (i + 1) = (k * m + i) + 1 by ring, World.mean]
      have hc' : (k * m + i) / m = k := hc
      simp only [Fintype.sum_bool, World.step, coins, hc', hb, hV, hs1, hs0, ha, ite_true, Bool.false_eq_true, ite_false, Nat.add_sub_cancel]
      rfl
    rw [hstep, hstep]
    have t1 : tot Step.r (s1 :: R) = 1 + tot Step.r R := by rw [tot_cons]
    have t0 : tot Step.r (s0 :: R) = 0 + tot Step.r R := by rw [tot_cons]
    simp only [same]
    push_cast
    cases a
    · have i1 := one_coin hm h0 h1 π k hk i (by omega) (s1 :: R) θ (p * (1 / 2 - e)) (q * (1 / 2 + e)) (by positivity) (by positivity)
      have i2 := one_coin hm h0 h1 π k hk i (by omega) (s0 :: R) θ (p * (1 / 2 + e)) (q * (1 / 2 - e)) (by positivity) (by positivity)
      have k1 := mul_le_mul_of_nonneg_left (alike e hp hq h0 h1) (by positivity : 0 ≤ 2 * e * same e i)
      have k2 := mul_le_mul_of_nonneg_left hH2 (by positivity : 0 ≤ 2 * e)
      rw [t1] at i1; rw [t0] at i2; push_cast at i1 i2
      simp only [ite_true, ite_false, Bool.false_eq_true]
      nlinarith
    · have i1 := one_coin hm h0 h1 π k hk i (by omega) (s1 :: R) θ (p * (1 / 2 + e)) (q * (1 / 2 - e)) (by positivity) (by positivity)
      have i2 := one_coin hm h0 h1 π k hk i (by omega) (s0 :: R) θ (p * (1 / 2 - e)) (q * (1 / 2 + e)) (by positivity) (by positivity)
      have k1 := mul_le_mul_of_nonneg_left (alike e hp hq h0 h1) (by positivity : 0 ≤ 2 * e * same e i)
      have k2 := mul_le_mul_of_nonneg_left hH1 (by positivity : 0 ≤ 2 * e)
      rw [t1] at i1; rw [t0] at i2; push_cast at i1 i2
      simp only [ite_true, ite_false, reduceCtorEq]
      nlinarith

lemma all_coins (hm : 0 < m) (h0 : 0 ≤ e) (h1 : e < 1 / 2) (π : List (Step ℕ Bool) → ℕ → Bool) : ∀ (k : ℕ) R θ,
    ave k (fun θ => (coins m e h0 h1.le θ).mean π (tot Step.r) (k * m) R (k * m)) θ ≤ tot Step.r R + (k * m : ℕ) * (1 / 2 + e) - 2 * e * (k * same e m / 4)
  | 0, R, θ => by simp [ave, World.mean]
  | k + 1, R, θ => by
    have h := one_coin hm h0 h1 π k (all_coins hm h0 h1 π k) m le_rfl R θ (1 / 2) (1 / 2) (by norm_num) (by norm_num)
    rw [ave, show (k + 1) * m = k * m + m by ring]
    push_cast at h ⊢; norm_num at h ⊢; linarith

lemma told_coins (h0 : 0 ≤ e) (h1 : e ≤ 1 / 2) (θ : ℕ → Bool) : ∀ n R x, (coins m e h0 h1 θ).mean (fun _ x => θ ((x - 1) / m)) (tot Step.r) n R x = tot Step.r R + n * (1 / 2 + e)
  | 0, R, x => by simp [World.mean]
  | n + 1, R, x => by
    simp only [World.mean, told_coins h0 h1 θ n, Fintype.sum_bool, tot_cons]
    simp only [coins, World.step, ite_true, Bool.false_eq_true, ite_false]; push_cast; ring

/-- **What chance must cost against being told the world**: `√(d N) / 12`, for `d` coins and `N = d m` acts, whoever acts and whatever its critic. The variance of a pay is a quarter at most, so this is `√(variance · N · d) / 6`.
The mean over fair coins; so for some coins too. -/
theorem root_dims {d : ℕ} (hm : 0 < m) : ∃ (e : ℝ) (h0 : 0 ≤ e) (h1 : e ≤ 1 / 2), ∀ (π : List (Step ℕ Bool) → ℕ → Bool) θ₀,
    √(d * (d * m : ℕ)) / 12 ≤ ave d (fun θ => (coins m e h0 h1 θ).mean (fun _ x => θ ((x - 1) / m)) (tot Step.r) (d * m) [] (d * m) - (coins m e h0 h1 θ).mean π (tot Step.r) (d * m) [] (d * m)) θ₀ := by
  have hm' : (1 : ℝ) ≤ m := by exact_mod_cast hm
  set r := √(m : ℝ) with hr
  have hr1 : 1 ≤ r := Real.one_le_sqrt.2 hm'
  have hr2 : r ^ 2 = m := Real.sq_sqrt (by positivity)
  have he0 : 0 ≤ 1 / (3 * r) := by positivity
  have he1 : 1 / (3 * r) < 1 / 2 := by rw [div_lt_div_iff₀ (by positivity) (by norm_num)]; linarith
  refine ⟨1 / (3 * r), he0, he1.le, fun π θ₀ => ?_⟩
  set e := 1 / (3 * r) with he
  have h := all_coins hm he0 he1 π d [] θ₀
  have hs := same_ge e (by nlinarith) m
  have hem : e ^ 2 * m = 1 / 9 := by rw [he, ← hr2]; field_simp; norm_num
  have her : e * m = r / 3 := by rw [he, ← hr2]; field_simp
  have hs' : 5 / 9 * (m : ℝ) ≤ same e m := by nlinarith
  have hroot : √((d : ℝ) * (d * m : ℕ)) = d * r := by
    push_cast; rw [show (d : ℝ) * (d * m) = d ^ 2 * m by ring, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)]
  have hl : ave d (fun θ => (coins m e he0 he1.le θ).mean (fun _ x => θ ((x - 1) / m)) (tot Step.r) (d * m) [] (d * m) - (coins m e he0 he1.le θ).mean π (tot Step.r) (d * m) [] (d * m)) θ₀ =
      (d * m : ℕ) * (1 / 2 + e) - ave d (fun θ => (coins m e he0 he1.le θ).mean π (tot Step.r) (d * m) [] (d * m)) θ₀ := by
    have := ave_lin (fun _ => (d * m : ℕ) * (1 / 2 + e)) (fun θ => (coins m e he0 he1.le θ).mean π (tot Step.r) (d * m) [] (d * m)) 1 (-1) d θ₀
    rw [ave_const] at this
    rw [show (d * m : ℕ) * (1 / 2 + e) - ave d (fun θ => (coins m e he0 he1.le θ).mean π (tot Step.r) (d * m) [] (d * m)) θ₀ = 1 * ((d * m : ℕ) * (1 / 2 + e)) + -1 * ave d (fun θ => (coins m e he0 he1.le θ).mean π (tot Step.r) (d * m) [] (d * m)) θ₀ by ring, ← this]
    congr 1; funext θ; rw [told_coins]; simp; ring
  rw [hl, hroot]
  rw [tot_nil, zero_add] at h
  have h2 := mul_le_mul_of_nonneg_left hs' (by positivity : 0 ≤ 2 * e * d / 4)
  have h3 : 2 * e * d / 4 * (5 / 9 * m) = 5 / 54 * (d * r) := by linear_combination (5 / 18 * d : ℝ) * her
  have h4 : 0 ≤ (d : ℝ) * r := by positivity
  linarith
end Blocks
end OneCourse
end Bamdp

#print axioms Bamdp.OneCourse.Course.noise_eq
#print axioms Bamdp.OneCourse.Course.noise_le
#print axioms Bamdp.OneCourse.Course.noise_judged
#print axioms Bamdp.OneCourse.start_not_enough
#print axioms Bamdp.OneCourse.critic_le
#print axioms Bamdp.OneCourse.Course.buys
#print axioms Bamdp.OneCourse.no_error_no_knowledge
#print axioms Bamdp.OneCourse.split_noise
#print axioms Bamdp.OneCourse.ladder_noise
#print axioms Bamdp.OneCourse.chance_is_spread
#print axioms Bamdp.OneCourse.chance_le
#print axioms Bamdp.OneCourse.chance_or_news
#print axioms Bamdp.OneCourse.news_alone
#print axioms Bamdp.OneCourse.piece_from_life
#print axioms Bamdp.OneCourse.price_from_life
#print axioms Bamdp.OneCourse.sizes_le
#print axioms Bamdp.OneCourse.comes_back
#print axioms Bamdp.OneCourse.ladder_nearly
#print axioms Bamdp.OneCourse.nearly_of
#print axioms Bamdp.OneCourse.root_dims
