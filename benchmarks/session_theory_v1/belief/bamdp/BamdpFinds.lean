import BamdpPlans
import BamdpOneLifeNoise

/-!
# Build and live: a claim about what an episode at a find pays, and nothing else

In `BamdpPlans` the rule compares pay to come under claims that keep changing, and each change can break a promise. With saved weights that comparison is not needed: whatever a learner has once become it can go on being. So a claim is about one thing, the pay of an episode at a learner's state.

A plan: practise so and so, then live by the state that comes of it, put back after each episode. The set of plans is arbitrary. The find of plan `x` pays `f x ⬝ᵥ θ` in an episode, between 0 and `p`; `f` is known, `θ` is not.
The rule: when the memory has learned `ℓ` in log det since the last time, take the plan whose claimed pay, widths included, times the episodes left once it is built, is largest. Build it, live it until the memory has learned `ℓ` more. While building nothing is noted.

**`finds`.** Whoever is paid in each episode at most what some plan's find pays is paid more in all by at most
`2 β √(N e^ℓ (v + X) room) + (p M + ε) (room / ℓ + 1)`, `M` the longest time a plan takes to build. The proof is short. A claim that does not come true is an error on the own path, and the widths have paid for it (`lost`). What is left is building, and a phase loses at most `p M` by it, however early it ends (`phases`). There is no broken promise, no assumption on when surprises come and no number of plans. Without the time to build, no one does better than by the best single find in every episode, so letting the plan change from episode to episode adds nothing to the comparison.
* `finds_exact`: without noise, nothing assumed of the memory. `finds_noisy`: with noise, chance `1 - δ`, for any nonempty set of plans; the rule is a measurable function of what was seen, by way of a list that comes near to every plan (`listing`).
* A phase may start from any saved state: `B w s x` is the time to build `x` from what the course `w` has saved by episode `s`. The theorem keeps that, with `M` the longest such time.
* No phase is cut short while it builds, because nothing is learned then. Noting the pays of practice as well would only add evidence; the theorem does not use them, and it counts what practice pays as nothing.
* `building_needed`: `(K - 1) M` cannot be avoided by any rule, with `K` wants of which one pays after `M` practices, even if progress is seen after each practice. `hidden_found`: in that world the rule loses `M` for each of about `K log (N / (K v))` phases, and the learning term. So the number of buildings is right there but for the logarithm.
* `finds_priced`: `M` cannot be dropped by weighing with the episodes left. A plan that takes half the life and claims twice as much is taken before one that takes one episode, and that costs a share of the life (by hand). If the claim is charged a price for each episode of building instead, no longest time is needed; against plans built in at most `M'` episodes it loses the learning term, `price M' + ε` for each episode and `p (M' + (p + ε) / price)` for each phase. With the price about `p √(phases / N)` that is of the order `p M' √(phases N)`: larger than the learning term by a factor `M'`, and the price is a number set beforehand.

**What was computed** (jobs 47154 and 47176, seed 1, 2 wants, pay noise 0.1, `β = 1`, `ℓ = 0.7`, 6 lives for each `N`; the best is the best find for the whole life, not paid for its building).
* Useful building takes a share of the life (a practice is worth `1 / N`, the worlds of `BamdpPlans`), `N` = 10, 20, 40, 80: the right-hand side with the widths of the own path is 6 to 10 times the best, and with the formula for `room` 59 to 69 times. The theorem says nothing there. The rule loses .87, .81, .77, .72 of the best. It is paid 26, 38, 46 and 55% of what the best plan that goes on improving makes; the rule of `BamdpPlans` was paid 51 to 76%.
* Building takes at most 10 episodes whatever `N` is: `N` = 80, 320, 1280, 5120: loss .23, .08, .02, under .01 of the best; right-hand side with the own widths 1.4, .49, .13, .04; with the formula 10.8, 3.9, 1.5, .7. So it says something from a few hundred episodes on, as soon as `M` times the number of phases is well below the life. No violations.
* With a price `√(d / N)` the rule built nothing in lives of up to 320 episodes.

* These runs use `β = 1`; `finds_noisy` asks for 7.2 to 8.7 here. With that `β` (job 47191, building at most 10, the same four `N`): loss .48, .15, .04, .01; right-hand side with the own widths 3.8, 1.2, .41, .14; with the formula 29, 15, 7.8, 4.2. So `finds_noisy` itself says nothing up to 5120 episodes. With `M` = 10 it begins to at about 10⁴ episodes for 2 unknown numbers, 9·10⁴ for 6, 10⁶ for 20.

What it does not say.
* The rule does not count what an episode teaches. Ten skills of which one pays, 100 practices each, 1000 episodes, and probes that show a tenth of a skill's pay at once: it makes 447, trying the probes first makes 890 (job 47191). `BamdpBuild` has a rule for that.
* The comparison is with finds that are built in at most `M` episodes. A plan that improves all life is covered up to what its state in each episode pays more than the best such find.
* `f` is known: one says beforehand which numbers a find's pay depends on. For a network that is an assumption. `d` of them unknown cost about `d log N` buildings.
* It is a rate for lives with many buildings in them. If the life has room for a few only, this rule is too eager, and that is seen in the numbers above.
* The largest claim over all plans is taken as given; how to find it is not dealt with.
No claim that anything here is new. It is optimism with few changes for linear pay (rarely switching OFUL) with a cost for each change, a find being an arm. Going back to a saved state is what replaces a bounded diameter or span in average-pay control (UCRL2, REGAL). These relations are from memory, no source was looked up.
-/

open Finset Matrix MeasureTheory ProbabilityTheory
open scoped ENNReal
open Bamdp.Gaussian Bamdp.LifeList Bamdp.Plans
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Finds

section Core
variable {k 𝒳 : Type*} [Fintype k] [DecidableEq k] {f : 𝒳 → k → ℝ} {b : ℕ → 𝒳 → ℕ} {choose : ℕ → Matrix k k ℝ → (k → ℝ) → 𝒳} {w : ℕ → Option 𝒳} {y r : ℕ → ℝ}
variable {v ℓ β p price ε X : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} {N M : ℕ}

/-- What an episode at a find with features `e` is claimed to pay, by the memory `(P, S)`: the estimate and `β` widths, but no more than `p`. -/
noncomputable def claim (β p : ℝ) (P : Matrix k k ℝ) (S e : k → ℝ) : ℝ := min p (hope β P S e)

/-- What a plan is worth in episode `s` by the memory: its claim, for each episode that is left once it is built. -/
noncomputable def worth (f : 𝒳 → k → ℝ) (b : ℕ → 𝒳 → ℕ) (β p : ℝ) (N s : ℕ) (P : Matrix k k ℝ) (S : k → ℝ) (x : 𝒳) : ℝ := claim β p P S (f x) * (N - s - b s x : ℕ)

/-- What an episode shows: the features of the find that is lived, and nothing (`none`) while it is being built. -/
def shows (f : 𝒳 → k → ℝ) (o : Option 𝒳) : k → ℝ := o.elim 0 f

lemma shows_le {c : ℝ} (A : Matrix k k ℝ) (hc : 0 ≤ c) (h : ∀ x, f x ⬝ᵥ A *ᵥ f x ≤ c) (o : Option 𝒳) : shows f o ⬝ᵥ A *ᵥ shows f o ≤ c := by
  cases o with
  | none => simpa [shows] using hc
  | some x => exact h x

lemma shows_sq {c : ℝ} (hc : 0 ≤ c) (h : ∀ x, f x ⬝ᵥ f x ≤ c) (o : Option 𝒳) : shows f o ⬝ᵥ shows f o ≤ c := by
  simpa using shows_le (f := f) 1 hc (by simpa using h) o

/-- **A life of phases.** A phase begins when the memory has learned `ℓ` since the last one. The plan `choose` takes by the memory of that time is built, which takes `b s x` episodes from what is saved in episode `s`, and its find is lived until the phase ends. `w t`: the find that is lived in episode `t`. `y`: the pays seen. -/
def Life (f : 𝒳 → k → ℝ) (b : ℕ → 𝒳 → ℕ) (v ℓ : ℝ) (P0 : Matrix k k ℝ) (S0 : k → ℝ) (choose : ℕ → Matrix k k ℝ → (k → ℝ) → 𝒳) (w : ℕ → Option 𝒳) (y : ℕ → ℝ) : Prop :=
  ∀ t, let φ := fun t => shows f (w t); let s := fresh v ℓ P0 φ t; let x := choose s (cov v P0 φ s) (center v P0 S0 φ y s); w t = if b s x ≤ t - s then some x else none

/-- A phase begins at 0 or at a refresh. -/
lemma begins {φ : ℕ → k → ℝ} : ∀ t, fresh v ℓ P0 φ t = 0 ∨ ∃ u < t, fresh v ℓ P0 φ (u + 1) = u + 1 ∧ fresh v ℓ P0 φ t = u + 1
  | 0 => Or.inl rfl
  | t + 1 => by
    by_cases h : fresh v ℓ P0 φ (t + 1) = t + 1
    · exact Or.inr ⟨t, by omega, h, h⟩
    · have e : fresh v ℓ P0 φ (t + 1) = fresh v ℓ P0 φ t := by rw [fresh] at h ⊢; split_ifs at h ⊢ <;> simp_all
      rw [e]
      exact (begins t).imp id fun ⟨u, h1, h2⟩ => ⟨u, by omega, h2⟩

lemma early (hv : 0 < v) (hP : P0.PosDef) (life : Life f b v ℓ P0 S0 choose w y) {t : ℕ} (hn : w t = none) :
    let φ := fun t => shows f (w t); let s := fresh v ℓ P0 φ t; t < s + b s (choose s (cov v P0 φ s) (center v P0 S0 φ y s)) := by
  intro φ s
  have h2 := life t
  have hs : s ≤ t := fresh_le (ℓ := ℓ) (φ := φ) hv hP t
  by_contra hc
  change w t = if b s (choose s (cov v P0 φ s) (center v P0 S0 φ y s)) ≤ t - s then _ else none at h2
  rw [hn, ite_eq_left (by omega)] at h2
  simp at h2

/-- What costs at most `C` in each phase costs at most `C (room / ℓ + 1)` in a life. -/
lemma phases {φ : ℕ → k → ℝ} [Nonempty k] {Λ C : ℝ} {a : ℕ → ℝ} (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hL0 : 0 ≤ Λ) (hL : ∀ t, φ t ⬝ᵥ φ t ≤ Λ) (hC : 0 ≤ C) (h : ∀ s < N, ∑ t ∈ range N with fresh v ℓ P0 φ t = s, a t ≤ C) :
    ∑ t ∈ range N, a t ≤ C * (room v Λ N P0 / ℓ + 1) := by
  set R := (range N).filter fun t => fresh v ℓ P0 φ (t + 1) = t + 1
  have h1 : ∀ t ∈ range N, fresh v ℓ P0 φ t ∈ insert 0 (R.image (· + 1)) := fun t ht => by
    rcases begins (v := v) (ℓ := ℓ) (P0 := P0) (φ := φ) t with e | ⟨u, hu, h2, h3⟩
    · exact mem_insert.2 (Or.inl e)
    · exact mem_insert.2 (Or.inr (mem_image.2 ⟨u, mem_filter.2 ⟨mem_range.2 (hu.trans (mem_range.1 ht)), h2⟩, h3.symm⟩))
  rw [← sum_fiberwise_of_maps_to h1]
  have h2 : ∀ s ∈ insert 0 (R.image (· + 1)), ∑ t ∈ range N with fresh v ℓ P0 φ t = s, a t ≤ C := fun s _ => by
    by_cases hs : s < N
    · exact h s hs
    · rw [filter_eq_empty_iff.2 fun t ht e => hs (by have := fresh_le (ℓ := ℓ) (φ := φ) hv hP t; rw [e] at this; exact this.trans_lt (mem_range.1 ht))]
      simpa using hC
  refine (sum_le_card_nsmul _ _ _ h2).trans ?_
  rw [nsmul_eq_mul, mul_comm C]
  refine mul_le_mul_of_nonneg_right ?_ hC
  have h3 : ((insert 0 (R.image (· + 1))).card : ℝ) ≤ R.card + 1 := by exact_mod_cast (card_insert_le _ _).trans (Nat.succ_le_succ card_image_le)
  have h4 := (le_div_iff₀ hℓ).2 ((refreshes (ℓ := ℓ) (φ := φ) hv hP N).trans (bits_le hv hP hL0 hL N))
  linarith

/-- **A claim that does not come true is an error on the own path**, and the widths have paid for it. So all that is lost is the learning term and `gap`: `p` for each episode of building, and in the others what the plan taken claims less than what is wanted. -/
lemma lost [Nonempty k] {Λ : ℝ} {gap : ℕ → ℝ} (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (life : Life f b v ℓ P0 S0 choose w y) (sure : Sure β (cov v P0 fun t => shows f (w t)) (center v P0 S0 (fun t => shows f (w t)) y) θ N)
    (hX : ∀ x, f x ⬝ᵥ P0 *ᵥ f x ≤ X) (hX0 : 0 ≤ X) (hL0 : 0 ≤ Λ) (hL : ∀ x, f x ⬝ᵥ f x ≤ Λ)
    (none_gap : ∀ t < N, w t = none → r t ≤ gap t)
    (some_gap : ∀ t < N, let φ := fun t => shows f (w t); let s := fresh v ℓ P0 φ t; let z := choose s (cov v P0 φ s) (center v P0 S0 φ y s); s ≤ t → b s z ≤ t - s → r t ≤ claim β p (cov v P0 φ s) (center v P0 S0 φ y s) (f z) + gap t) :
    ∑ t ∈ range N, r t ≤ ∑ t ∈ range N, shows f (w t) ⬝ᵥ θ + 2 * β * √(N * (Real.exp ℓ * ((v + X) * room v Λ N P0))) + ∑ t ∈ range N, gap t := by
  set φ := fun t => shows f (w t)
  have hJ := bits_le (φ := φ) hv hP hL0 (fun t => shows_sq hL0 hL (w t)) N
  have hw := mul_le_mul_of_nonneg_left ((widths (φ := φ) (X := X) hv hP hℓ (fun t => shows_le P0 hX0 hX (w t)) N).trans (Real.sqrt_le_sqrt (by gcongr :
    (N : ℝ) * (Real.exp ℓ * ((v + X) * (Real.log P0.det - Real.log (cov v P0 φ N).det))) ≤ N * (Real.exp ℓ * ((v + X) * room v Λ N P0))))) (by positivity : 0 ≤ 2 * β)
  have h1 : ∀ t ∈ range N, r t ≤ φ t ⬝ᵥ θ + 2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t) + gap t := fun t ht => by
    have ht := mem_range.1 ht
    by_cases hn : w t = none
    · have h0 : φ t = 0 := by simp [φ, shows, hn]
      have h2 : 0 ≤ 2 * β * width (cov v P0 φ (fresh v ℓ P0 φ t)) (φ t) := mul_nonneg (by positivity) (Real.sqrt_nonneg _)
      rw [show φ t ⬝ᵥ θ = 0 by simp [h0]]; linarith [none_gap t ht hn]
    · have h2 := life t
      have hs := fresh_le (ℓ := ℓ) (φ := φ) hv hP t
      set s := fresh v ℓ P0 φ t
      set z := choose s (cov v P0 φ s) (center v P0 S0 φ y s)
      change w t = if b s z ≤ t - s then some z else none at h2
      by_cases h : b s z ≤ t - s
      · rw [ite_eq_left h] at h2
        have e1 : φ t = f z := by simp only [φ, shows, h2]; rfl
        have h5 := (abs_le.1 (sure s (hs.trans ht.le) (f z))).2
        rw [dotProduct_sub] at h5
        have h7 : claim β p (cov v P0 φ s) (center v P0 S0 φ y s) (f z) ≤ f z ⬝ᵥ θ + 2 * β * width (cov v P0 φ s) (f z) := (min_le_right _ _).trans (by simp only [hope]; linarith)
        have h8 : r t ≤ claim β p (cov v P0 φ s) (center v P0 S0 φ y s) (f z) + gap t := some_gap t ht hs h
        rw [e1]; linarith
      · rw [ite_eq_right h] at h2; exact absurd h2 hn
  have h2 := sum_le_sum h1
  simp only [sum_add_distrib, ← mul_sum] at h2
  linarith

/-- A sure memory claims no less than the truth. -/
lemma claim_ge {P : Matrix k k ℝ} {S e : k → ℝ} (h : |e ⬝ᵥ (S - θ)| ≤ β * width P e) (hp : e ⬝ᵥ θ ≤ p) : e ⬝ᵥ θ ≤ claim β p P S e := by
  have h4 := (abs_le.1 h).1
  rw [dotProduct_sub] at h4
  exact le_min hp (by simp only [hope]; linarith)

/-- **The theorem.** Plans: a set of any size. The find of plan `x` pays `f x ⬝ᵥ θ` in an episode, between 0 and `p`, and it is built in `b s x ≤ M` episodes from what is saved in episode `s`. The rule takes a plan that is worth most by its memory (to within `ε`), builds it, and lives it until the memory has learned `ℓ` more.
Then whoever is paid in each episode at most what some plan's find pays is paid more in all by at most the learning term, and `p M` for each phase. There are at most `room / ℓ + 1` phases. No broken promises, nothing on when surprises come, no number of plans. -/
theorem finds [Nonempty k] {Λ : ℝ} (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (hε : 0 ≤ ε) (h0 : ∀ x, 0 ≤ f x ⬝ᵥ θ) (hp : ∀ x, f x ⬝ᵥ θ ≤ p)
    (near : ∀ s P S x, worth f b β p N s P S x ≤ worth f b β p N s P S (choose s P S) + ε) (life : Life f b v ℓ P0 S0 choose w y) (sure : Sure β (cov v P0 fun t => shows f (w t)) (center v P0 S0 (fun t => shows f (w t)) y) θ N)
    (hX : ∀ x, f x ⬝ᵥ P0 *ᵥ f x ≤ X) (hX0 : 0 ≤ X) (hL0 : 0 ≤ Λ) (hL : ∀ x, f x ⬝ᵥ f x ≤ Λ) (hb : ∀ s x, b s x ≤ M) (other : ∀ t < N, ∃ x, r t ≤ f x ⬝ᵥ θ) :
    ∑ t ∈ range N, r t ≤ ∑ t ∈ range N, shows f (w t) ⬝ᵥ θ + 2 * β * √(N * (Real.exp ℓ * ((v + X) * room v Λ N P0))) + (p * M + ε) * (room v Λ N P0 / ℓ + 1) := by
  have hp0 : 0 ≤ p := (h0 (choose 0 P0 S0)).trans (hp _)
  set φ := fun t => shows f (w t)
  let z : ℕ → 𝒳 := fun s => choose s (cov v P0 φ s) (center v P0 S0 φ y s)
  -- in a phase from `s`: `p` while building, then an equal share of what the building of the best could cost more
  let g : ℕ → ℕ → ℝ := fun s t => if t < s + b s (z s) then p else (p * (M - b s (z s)) + ε) / (N - s - b s (z s) : ℕ)
  have hM : ∀ s, (0 : ℝ) ≤ M - b s (z s) := fun s => sub_nonneg.2 (by exact_mod_cast hb s (z s))
  have g0 : ∀ s t, 0 ≤ g s t := fun s t => by simp only [g]; split_ifs; exacts [hp0, div_nonneg (add_nonneg (mul_nonneg hp0 (hM s)) hε) (Nat.cast_nonneg _)]
  have cost := phases (N := N) (φ := φ) (a := fun t => g (fresh v ℓ P0 φ t) t) (C := p * M + ε) hv hP hℓ hL0 (fun t => shows_sq hL0 hL (w t)) (by positivity) fun s hs => ?_
  refine (lost (p := p) (gap := fun t => g (fresh v ℓ P0 φ t) t) hv hP hℓ hβ life sure hX hX0 hL0 hL (fun t ht hn => ?_) fun t ht hs h => ?_).trans (by linarith)
  · obtain ⟨x, hx⟩ := other t ht
    have h3 : t < fresh v ℓ P0 φ t + b (fresh v ℓ P0 φ t) (z (fresh v ℓ P0 φ t)) := early hv hP life hn
    simp only [g, ite_eq_left h3]; exact hx.trans (hp x)
  · obtain ⟨x, hx⟩ := other t ht
    change fresh v ℓ P0 φ t ≤ t at hs
    change b (fresh v ℓ P0 φ t) (z (fresh v ℓ P0 φ t)) ≤ t - fresh v ℓ P0 φ t at h
    change r t ≤ claim β p (cov v P0 φ (fresh v ℓ P0 φ t)) (center v P0 S0 φ y (fresh v ℓ P0 φ t)) (f (z (fresh v ℓ P0 φ t))) + g (fresh v ℓ P0 φ t) t
    set s := fresh v ℓ P0 φ t
    set c := claim β p (cov v P0 φ s) (center v P0 S0 φ y s) (f (z s))
    have h3 : worth f b β p N s _ _ x ≤ c * (N - s - b s (z s) : ℕ) + ε := near s (cov v P0 φ s) (center v P0 S0 φ y s) x
    have h4 := claim_ge (sure s (hs.trans ht.le) (f x)) (hp x)
    have hR : (0 : ℝ) < (N - s - b s (z s) : ℕ) := by exact_mod_cast (by omega : 0 < N - s - b s (z s))
    have hR' : ((N - s - b s (z s) : ℕ) : ℝ) = N - s - b s (z s) := by rw [Nat.cast_sub (by omega), Nat.cast_sub (by omega)]
    have h5 : (f x ⬝ᵥ θ) * (N - s - b s x) ≤ worth f b β p N s (cov v P0 φ s) (center v P0 S0 φ y s) x := by
      have : ((N : ℝ) - s - b s x) ≤ (N - s - b s x : ℕ) := by
        have : N ≤ (N - s - b s x) + s + b s x := by omega
        have : (N : ℝ) ≤ (N - s - b s x : ℕ) + s + b s x := by exact_mod_cast this
        linarith
      exact (mul_le_mul_of_nonneg_left this (h0 x)).trans (mul_le_mul_of_nonneg_right h4 (Nat.cast_nonneg _))
    have h6 : (f x ⬝ᵥ θ) * (b s x - b s (z s)) ≤ p * (M - b s (z s)) :=
      (mul_le_mul_of_nonneg_left (sub_le_sub_right (by exact_mod_cast hb s x) _) (h0 x)).trans (mul_le_mul_of_nonneg_right (hp x) (hM s))
    have h7 : f x ⬝ᵥ θ - c ≤ (p * (M - b s (z s)) + ε) / (N - s - b s (z s) : ℕ) := by
      rw [le_div_iff₀ hR]; rw [hR'] at h3 ⊢; nlinarith
    simp only [g, ite_eq_right (by omega : ¬ t < s + b s (z s))]; linarith
  · have h1 : ∑ t ∈ range N with fresh v ℓ P0 φ t = s, g (fresh v ℓ P0 φ t) t ≤ ∑ t ∈ Ico s N, g s t := by
      rw [sum_congr rfl fun t ht => by rw [(mem_filter.1 ht).2]]
      refine sum_le_sum_of_subset_of_nonneg (fun t ht => ?_) fun t _ _ => g0 s t
      obtain ⟨a, e⟩ := mem_filter.1 ht
      exact mem_Ico.2 ⟨e ▸ fresh_le hv hP t, mem_range.1 a⟩
    refine h1.trans ?_
    have hb' : p * b s (z s) ≤ p * M := mul_le_mul_of_nonneg_left (by exact_mod_cast hb s (z s)) hp0
    by_cases hN : N ≤ s + b s (z s)
    · rw [sum_congr rfl fun t ht => show g s t = p from ite_eq_left ((mem_Ico.1 ht).2.trans_le hN), sum_const, Nat.card_Ico, nsmul_eq_mul, mul_comm]
      have : ((N - s : ℕ) : ℝ) ≤ b s (z s) := by exact_mod_cast (by omega : N - s ≤ b s (z s))
      linarith [mul_le_mul_of_nonneg_left this hp0]
    · rw [← sum_Ico_consecutive _ (Nat.le_add_right s (b s (z s))) (not_le.1 hN).le, sum_congr rfl fun t ht => show g s t = p from ite_eq_left (mem_Ico.1 ht).2,
        sum_congr (s₁ := Ico (s + b s (z s)) N) rfl fun t ht => show g s t = _ from ite_eq_right (not_lt.2 (mem_Ico.1 ht).1), sum_const, sum_const, Nat.card_Ico, Nat.card_Ico, nsmul_eq_mul, nsmul_eq_mul, ← Nat.sub_sub, Nat.add_sub_cancel_left,
        mul_div_cancel₀ _ (by exact_mod_cast (by omega : N - s - b s (z s) ≠ 0))]
      linarith

/-- **No longest building time.** Weighing by the episodes left cannot do without one: a plan that takes half the life to build is taken if its claim is twice as high, and the next one again. If instead each episode of building is charged `price` in the claim, plans may take any time. Then the loss to whoever keeps to plans built in at most `M'` episodes, a number the rule does not know,
has `price M' + ε` for each episode and `p (M' + (p + ε) / price)` for each phase in place of `p M`. With `price` about `p √(phases / N)` this is of the order `p M' √(phases N)`. -/
theorem finds_priced [Nonempty k] {Λ : ℝ} {M' : ℕ} (hv : 0 < v) (hP : P0.PosDef) (hℓ : 0 < ℓ) (hβ : 0 ≤ β) (hc : 0 < price) (hε : 0 ≤ ε) (h0 : ∀ x, 0 ≤ f x ⬝ᵥ θ) (hp : ∀ x, f x ⬝ᵥ θ ≤ p)
    (near : ∀ s P S x, claim β p P S (f x) - price * b s x ≤ claim β p P S (f (choose s P S)) - price * b s (choose s P S) + ε) (life : Life f b v ℓ P0 S0 choose w y) (sure : Sure β (cov v P0 fun t => shows f (w t)) (center v P0 S0 (fun t => shows f (w t)) y) θ N)
    (hX : ∀ x, f x ⬝ᵥ P0 *ᵥ f x ≤ X) (hX0 : 0 ≤ X) (hL0 : 0 ≤ Λ) (hL : ∀ x, f x ⬝ᵥ f x ≤ Λ) (other : ∀ t < N, ∃ x, (∀ s, b s x ≤ M') ∧ r t ≤ f x ⬝ᵥ θ) :
    ∑ t ∈ range N, r t ≤ ∑ t ∈ range N, shows f (w t) ⬝ᵥ θ + 2 * β * √(N * (Real.exp ℓ * ((v + X) * room v Λ N P0))) + p * (M' + (p + ε) / price) * (room v Λ N P0 / ℓ + 1) + N * (price * M' + ε) := by
  have hp0 : 0 ≤ p := (h0 (choose 0 P0 S0)).trans (hp _)
  set φ := fun t => shows f (w t)
  let z : ℕ → 𝒳 := fun s => choose s (cov v P0 φ s) (center v P0 S0 φ y s)
  let g : ℕ → ℕ → ℝ := fun s t => if t < s + b s (z s) then p else 0
  have g0 : ∀ s t, 0 ≤ g s t := fun s t => by simp only [g]; split_ifs; exacts [hp0, le_rfl]
  have hM0 : 0 ≤ price * M' + ε := by positivity
  have h1 := lost (p := p) (r := r) (gap := fun t => g (fresh v ℓ P0 φ t) t + (price * M' + ε)) hv hP hℓ hβ life sure hX hX0 hL0 hL (fun t ht hn => ?_) fun t ht hs h => ?_
  · have h2 := phases (N := N) (φ := φ) (a := fun t => g (fresh v ℓ P0 φ t) t) (C := p * (M' + (p + ε) / price)) hv hP hℓ hL0 (fun t => shows_sq hL0 hL (w t)) (by positivity) fun s hs => ?_
    · rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul] at h1; linarith
    -- a plan is taken only if it is not dearer than its largest pay allows
    obtain ⟨x, hx, -⟩ := other s hs
    have h3 : claim β p _ _ (f x) - price * b s x ≤ claim β p _ _ (f (z s)) - price * b s (z s) + ε := near s (cov v P0 φ s) (center v P0 S0 φ y s) x
    have h4 := (h0 x).trans (claim_ge (sure s hs.le (f x)) (hp x))
    have h7 : claim β p (cov v P0 φ s) (center v P0 S0 φ y s) (f (z s)) ≤ p := min_le_left _ _
    have h8 : price * b s x ≤ price * M' := mul_le_mul_of_nonneg_left (by exact_mod_cast hx s) hc.le
    have h9 : (b s (z s) : ℝ) ≤ M' + (p + ε) / price := le_of_mul_le_mul_left (by rw [mul_add, mul_div_cancel₀ _ hc.ne']; linarith) hc
    calc _ ≤ ∑ t ∈ Ico s (s + b s (z s)), p := by
          rw [sum_congr rfl fun t ht => by rw [(mem_filter.1 ht).2], ← sum_filter]
          refine sum_le_sum_of_subset_of_nonneg (fun t ht => ?_) fun _ _ _ => hp0
          obtain ⟨a, e⟩ := mem_filter.1 ht
          exact mem_Ico.2 ⟨(mem_filter.1 a).2 ▸ fresh_le hv hP t, e⟩
      _ = p * b s (z s) := by simp [mul_comm]
      _ ≤ _ := mul_le_mul_of_nonneg_left h9 hp0
  · obtain ⟨x, -, hx⟩ := other t ht
    have h3 : t < fresh v ℓ P0 φ t + b (fresh v ℓ P0 φ t) (z (fresh v ℓ P0 φ t)) := early hv hP life hn
    simp only [g, ite_eq_left h3]; linarith [hx.trans (hp x)]
  · obtain ⟨x, hm, hx⟩ := other t ht
    change fresh v ℓ P0 φ t ≤ t at hs
    change r t ≤ claim β p (cov v P0 φ (fresh v ℓ P0 φ t)) (center v P0 S0 φ y (fresh v ℓ P0 φ t)) (f (z (fresh v ℓ P0 φ t))) + (g (fresh v ℓ P0 φ t) t + _)
    set s := fresh v ℓ P0 φ t
    have h3 : claim β p _ _ (f x) - price * b s x ≤ claim β p _ _ (f (z s)) - price * b s (z s) + ε := near s (cov v P0 φ s) (center v P0 S0 φ y s) x
    have h4 := claim_ge (sure s (hs.trans ht.le) (f x)) (hp x)
    have h8 : price * b s x ≤ price * M' := mul_le_mul_of_nonneg_left (by exact_mod_cast hm s) hc.le
    have h9 : 0 ≤ price * b s (z s) := by positivity
    linarith [g0 s t]
end Core

/-! ### The rule for any set of plans, and noise -/

/-- A tame draw stays tame if which one is drawn is known before. -/
lemma tame_pick {J Ω : Type*} [Countable J] {𝒢 : MeasurableSpace Ω} {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} {v : ℝ} (h𝒢 : 𝒢 ≤ mΩ) {τ : Ω → J} (hτ : ∀ j, MeasurableSet[𝒢] {ω | τ ω = j}) {a : J → ℝ} {z : J → Ω → ℝ} (T : ∀ j, Tame Pr 𝒢 v (fun _ => a j) (z j)) :
    Tame Pr 𝒢 v (fun ω => a (τ ω)) fun ω => z (τ ω) ω := by
  intro x G mG
  let E : J → Set Ω := fun j => {ω | τ ω = j}
  have mE : ∀ j, MeasurableSet (E j) := fun j => h𝒢 _ (hτ j)
  have hU : (⋃ j, E j) = Set.univ := by ext ω; simp [E]
  have hd : Pairwise (Function.onFun Disjoint E) := fun i j hij => Set.disjoint_left.2 fun ω h1 h2 => hij (h1.symm.trans h2)
  have split : ∀ F : Ω → ℝ≥0∞, ∫⁻ ω, F ω ∂Pr = ∑' j, ∫⁻ ω in E j, F ω ∂Pr := fun F => by rw [← lintegral_iUnion mE hd, hU, Measure.restrict_univ]
  rw [split, split]
  refine tsum_le_tsum fun j => ?_
  have h := T j x ((E j).indicator G) (mG.indicator (hτ j))
  rw [← lintegral_indicator (mE j), ← lintegral_indicator (mE j)]
  refine le_trans (le_of_eq (lintegral_congr fun ω => ?_)) h
  by_cases hω : ω ∈ E j
  · have e : τ ω = j := hω
    simp only [Set.indicator_of_mem hω, e]
  · simp only [Set.indicator_of_notMem hω, zero_mul]

section Noise
variable {k 𝒳 Ω : Type*} [Fintype k] [DecidableEq k] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ}
variable {v ℓ β p ε X : ℝ} {P0 : Matrix k k ℝ} {S0 θ : k → ℝ} {N : ℕ}

lemma worth_le {f : 𝒳 → k → ℝ} {b : ℕ → 𝒳 → ℕ} (hp0 : 0 ≤ p) (s : ℕ) (P : Matrix k k ℝ) (S : k → ℝ) (x : 𝒳) : worth f b β p N s P S x ≤ p * N :=
  (mul_le_mul_of_nonneg_right (min_le_left _ _) (Nat.cast_nonneg _)).trans (mul_le_mul_of_nonneg_left (by exact_mod_cast (Nat.sub_le _ _).trans (Nat.sub_le _ _)) hp0)

/-- In any set of plans one is worth most, to within `ε`. -/
lemma near_ex [Nonempty 𝒳] (f : 𝒳 → k → ℝ) (b : ℕ → 𝒳 → ℕ) (hp0 : 0 ≤ p) (hε : 0 < ε) (s : ℕ) (P : Matrix k k ℝ) (S : k → ℝ) : ∃ z, ∀ x, worth f b β p N s P S x ≤ worth f b β p N s P S z + ε := by
  have hb : BddAbove (Set.range (worth f b β p N s P S)) := ⟨p * N, by rintro _ ⟨x, rfl⟩; exact worth_le hp0 s P S x⟩
  obtain ⟨_, ⟨z, rfl⟩, h⟩ := exists_lt_of_lt_csSup (Set.range_nonempty _) (sub_lt_self (sSup (Set.range (worth f b β p N s P S))) hε)
  exact ⟨z, fun x => by linarith [le_csSup hb ⟨x, rfl⟩]⟩

/-- **The choice** in a phase that begins in episode `s`, from the memory `(P, S)`: the first plan of a list that is worth most, to within `ε`. -/
noncomputable def choose (f : ℕ → k → ℝ) (b : ℕ → ℕ → ℕ) (β p : ℝ) (N : ℕ) (ε : ℝ) (s : ℕ) (P : Matrix k k ℝ) (S : k → ℝ) : ℕ :=
  if h : ∃ z, ∀ x, worth f b β p N s P S x ≤ worth f b β p N s P S z + ε then Nat.find h else 0

lemma choose_near {f : ℕ → k → ℝ} {b : ℕ → ℕ → ℕ} (hp0 : 0 ≤ p) (hε : 0 < ε) (s : ℕ) (P : Matrix k k ℝ) (S : k → ℝ) (x : ℕ) : worth f b β p N s P S x ≤ worth f b β p N s P S (choose f b β p N ε s P S) + ε := by
  have h := near_ex (β := β) (N := N) f b hp0 hε s P S
  rw [choose, dite_eq_left h]
  exact Nat.find_spec h x

/-- What is paid when the find `o` is lived in episode `t`; nothing is noted while building. -/
def seen (pay : Ω → ℕ → 𝒳 → ℝ) (ω : Ω) (t : ℕ) (o : Option 𝒳) : ℝ := o.elim 0 (pay ω t)

/-- One life of the agent. `B w s x`: how long it takes to build plan `x` from what is saved in episode `s`, after the course `w`. `c`: how it chooses. -/
theorem life_exists (f : 𝒳 → k → ℝ) {B : (ℕ → Option 𝒳) → ℕ → 𝒳 → ℕ} (hB : ∀ s w w', (∀ u < s, w u = w' u) → B w s = B w' s) (hv : 0 < v) (hP : P0.PosDef) (c : (𝒳 → ℕ) → ℕ → Matrix k k ℝ → (k → ℝ) → 𝒳) (y : ℕ → Option 𝒳 → ℝ) :
    ∃ w : ℕ → Option 𝒳, Life f (B w) v ℓ P0 S0 (fun s => c (B w s) s) w fun t => y t (w t) :=
  exists_seq (fun w t => let φ := fun t => shows f (w t); let s := fresh v ℓ P0 φ t; let x := c (B w s) s (cov v P0 φ s) (center v P0 S0 φ (fun t => y t (w t)) s); if B w s x ≤ t - s then some x else none) fun w w' t h => by
    have h0 : ∀ u < t, shows f (w u) = shows f (w' u) := fun u hu => by rw [h u hu]
    have hf := fresh_le (ℓ := ℓ) (φ := fun t => shows f (w' t)) hv hP t
    simp only []
    rw [fresh_congr (φ' := fun t => shows f (w' t)) hv hP h0, cov_congr (φ' := fun t => shows f (w' t)) fun u hu => h0 u (lt_of_lt_of_le hu hf),
      center_congr (φ' := fun t => shows f (w' t)) (y' := fun t => y t (w' t)) (fun u hu => h0 u (lt_of_lt_of_le hu hf)) fun u hu => by rw [h u (lt_of_lt_of_le hu hf)],
      hB _ w w' fun u hu => h u (lt_of_lt_of_le hu hf)]

variable {f : ℕ → k → ℝ} {B : (ℕ → Option ℕ) → ℕ → ℕ → ℕ} {pay : Ω → ℕ → ℕ → ℝ} {w : Ω → ℕ → Option ℕ}

/-- The agent knows what it lives before it is paid for it. -/
lemma known (hv : 0 < v) (hP : P0.PosDef) (hp0 : 0 ≤ p) (hε : 0 < ε) (hB : ∀ s w w', (∀ u < s, w u = w' u) → B w s = B w' s) (mpay : ∀ t x, Measurable[ℱ (t + 1)] fun ω => pay ω t x)
    (life : ∀ ω, Life f (B (w ω)) v ℓ P0 S0 (choose f (B (w ω)) β p N ε) (w ω) fun t => seen pay ω t (w ω t)) :
    ∀ t o, MeasurableSet[ℱ t] {ω | w ω t = o} := fun t => by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro o
    let _ : MeasurableSpace Ω := ℱ t
    have mw : ∀ u < t, ∀ o, MeasurableSet {ω | w ω u = o} := fun u hu o => ℱ.mono hu.le _ (ih u hu o)
    have hm := meas_memory (v := v) (ℓ := ℓ) (P0 := P0) (S0 := S0) (φ := fun ω t => shows f (w ω t)) (y := fun ω t => seen pay ω t (w ω t)) (t := t) hv hP
      (fun u hu => meas_at (F := fun o _ => shows f o) (fun _ => measurable_const) (mw u hu))
      (fun u hu => meas_at (F := fun o ω => seen pay ω u o) (fun o => by
        cases o with
        | none => exact measurable_const
        | some x => exact (mpay u x).mono (ℱ.mono hu) le_rfl) (mw u hu))
    have hs := fun ω => fresh_le (ℓ := ℓ) (φ := fun t => shows f (w ω t)) hv hP t
    have h1 := meas_at (F := fun j ω => cov v P0 (fun t => shows f (w ω t)) (min j t)) (fun j => (hm _ (min_le_right _ _)).1) (hm t le_rfl).2.2
    have h2 := meas_at (F := fun j ω => center v P0 S0 (fun t => shows f (w ω t)) (fun t => seen pay ω t (w ω t)) (min j t)) (fun j => (hm _ (min_le_right _ _)).2.1) (hm t le_rfl).2.2
    simp only [fun ω => min_eq_left (hs ω)] at h1 h2
    have h5 : Measurable fun ω => fresh v ℓ P0 (fun t => shows f (w ω t)) t := measurable_to_countable' (hm t le_rfl).2.2
    set s := fun ω => fresh v ℓ P0 (fun t => shows f (w ω t)) t
    set P := fun ω => cov v P0 (fun t => shows f (w ω t)) (s ω)
    set S := fun ω => center v P0 S0 (fun t => shows f (w ω t)) (fun t => seen pay ω t (w ω t)) (s ω)
    -- the course so far is one of countably many, and it says how long each plan takes to build
    let _ : MeasurableSpace (Option ℕ) := ⊤
    have h7 : Measurable fun ω => ((fun u : Fin t => w ω u), s ω) := (measurable_pi_iff.2 fun u : Fin t => measurable_to_countable' (mw u u.2)).prodMk h5
    have h8 : ∀ x, Measurable fun ω => B (w ω) (s ω) x := fun x => by
      have := (Measurable.of_discrete (f := fun q : (Fin t → Option ℕ) × ℕ => B (fun u => if h : u < t then q.1 ⟨u, h⟩ else none) q.2 x)).comp h7
      convert this using 1
      funext ω
      exact congrFun (hB _ _ _ fun u hu => by simp only []; rw [dite_eq_left (hu.trans_le (hs ω))]) x
    have h3 : ∀ x, Measurable fun ω => worth f (B (w ω)) β p N (s ω) (P ω) (S ω) x := fun x =>
      (measurable_const.min ((meas_dot measurable_const h2).add ((meas_dot measurable_const (meas_mulVec h1 measurable_const)).sqrt.const_mul β))).mul
        ((Measurable.of_discrete (f := fun q : ℕ × ℕ => ((N - q.1 - q.2 : ℕ) : ℝ))).comp (h5.prodMk (h8 x)))
    have ex : ∀ ω, ∃ n, ∀ j, worth f (B (w ω)) β p N (s ω) (P ω) (S ω) j ≤ worth f (B (w ω)) β p N (s ω) (P ω) (S ω) n + ε := fun ω => near_ex f _ hp0 hε _ _ _
    have h4 : Measurable fun ω => choose f (B (w ω)) β p N ε (s ω) (P ω) (S ω) := by
      have e : (fun ω => choose f (B (w ω)) β p N ε (s ω) (P ω) (S ω)) = fun ω => Nat.find (ex ω) := funext fun ω => by rw [choose, dite_eq_left (ex ω)]
      rw [e]
      refine measurable_find ex fun n => ?_
      rw [show {ω | ∀ j, worth f (B (w ω)) β p N (s ω) (P ω) (S ω) j ≤ worth f (B (w ω)) β p N (s ω) (P ω) (S ω) n + ε} = ⋂ j, {ω | worth f (B (w ω)) β p N (s ω) (P ω) (S ω) j ≤ worth f (B (w ω)) β p N (s ω) (P ω) (S ω) n + ε} by ext ω; simp]
      exact MeasurableSet.iInter fun j => measurableSet_le (h3 j) ((h3 n).add_const ε)
    have h9 : Measurable fun ω => B (w ω) (s ω) (choose f (B (w ω)) β p N ε (s ω) (P ω) (S ω)) := meas_at (F := fun x ω => B (w ω) (s ω) x) h8 fun x => h4 (measurableSet_singleton x)
    have h6 := (h5.prodMk (h4.prodMk h9)) (Set.to_countable {j : ℕ × ℕ × ℕ | (if j.2.2 ≤ t - j.1 then some j.2.1 else none) = o}).measurableSet
    convert h6 using 1
    ext ω
    have := life ω t
    simp only [Set.mem_ofPred_eq, Set.mem_preimage]
    rw [this]

/-- With chance `1 - δ` the memory is within `β` widths at all times. -/
theorem sure_noisy [Nonempty k] {Λ δ : ℝ} (hB : ∀ s w w', (∀ u < s, w u = w' u) → B w s = B w' s) (hv : 0 < v) (hP : P0.PosDef) (hp0 : 0 ≤ p) (hε : 0 < ε) (hL0 : 0 ≤ Λ) (hL : ∀ x, f x ⬝ᵥ f x ≤ Λ) (hδ : 0 < δ) (hβ : √(Belief.energy P0 S0 θ + room v Λ N P0 + 2 * Real.log (1 / δ)) ≤ β)
    (mpay : ∀ t x, Measurable[ℱ (t + 1)] fun ω => pay ω t x) (tame : ∀ t x, Tame Pr (ℱ t) v (fun _ => f x ⬝ᵥ θ) fun ω => pay ω t x) (life : ∀ ω, Life f (B (w ω)) v ℓ P0 S0 (choose f (B (w ω)) β p N ε) (w ω) fun t => seen pay ω t (w ω t)) :
    Pr {ω | ¬ Sure β (cov v P0 fun t => shows f (w ω t)) (center v P0 S0 (fun t => shows f (w ω t)) fun t => seen pay ω t (w ω t)) θ N} ≤ ENNReal.ofReal δ := by
  have hk := known hv hP hp0 hε hB mpay life
  have h1 := sure_tame (S0 := S0) (θ := θ) (φ := fun ω t => shows f (w ω t)) (y := fun ω t => seen pay ω t (w ω t))
    (fun t => by let _ : MeasurableSpace Ω := ℱ t; exact meas_at (F := fun o _ => shows f o) (fun _ => measurable_const) (hk t))
    (fun t => by
      let _ : MeasurableSpace Ω := ℱ (t + 1)
      exact meas_at (F := fun o ω => seen pay ω t o) (fun o => by
        cases o with
        | none => exact measurable_const
        | some x => exact mpay t x) fun o => ℱ.mono (Nat.le_succ t) _ (hk t o)) hv hP hδ N
    fun t _ => tame_pick (a := fun o => shows f o ⬝ᵥ θ) (z := fun o ω => seen pay ω t o) (ℱ.le t) (hk t) fun o => by
      cases o with
      | some x => exact tame t x
      | none =>
        intro x G _
        refine lintegral_mono fun ω => ?_
        have : Real.exp (x * (seen pay ω t none - shows f none ⬝ᵥ θ) - x ^ 2 * v / 2) ≤ 1 := Real.exp_le_one_iff.2 (by simp only [seen, shows, Option.elim, zero_dotProduct]; nlinarith [mul_nonneg (sq_nonneg x) hv.le])
        exact (mul_le_mul_right (ENNReal.ofReal_le_one.2 this) _).trans_eq (mul_one _)
  refine le_trans (measure_mono fun ω hω => ?_) h1
  by_contra hno
  refine hω fun n hn x => ?_
  have h3 := not_le.1 fun h => hno ⟨n, hn, h⟩
  have a1 := bits_le (φ := fun t => shows f (w ω t)) hv hP hL0 (fun t => by simp only [shows]; cases w ω t <;> simp [hL, hL0]) N
  have a2 : Real.log P0.det - Real.log (cov v P0 (fun t => shows f (w ω t)) n).det ≤ Real.log P0.det - Real.log (cov v P0 (fun t => shows f (w ω t)) N).det := by
    rw [← bits hv hP, ← bits hv hP]
    exact sum_le_sum_of_subset_of_nonneg (range_mono hn) fun t _ _ => bit_nonneg hv hP t
  exact (off_le (cov_pos hv hP n) _ _ _).trans (mul_le_mul_of_nonneg_right ((Real.sqrt_le_sqrt (by linarith)).trans hβ) (Real.sqrt_nonneg _))

/-- **Any set of plans can be gone through as a list**: for each plan there are some on the list that show nearly the same. -/
lemma listing [Nonempty 𝒳] (f : 𝒳 → k → ℝ) : ∃ l : ℕ → 𝒳, ∀ x, ∀ η > 0, ∃ j, ∀ i, |f (l j) i - f x i| ≤ η := by
  have : Nonempty (Set.range f) := ⟨⟨_, Classical.arbitrary 𝒳, rfl⟩⟩
  obtain ⟨u, hu⟩ := TopologicalSpace.exists_dense_seq (Set.range f)
  have ex : ∀ n, ∃ x, f x = (u n).1 := fun n => (u n).2
  choose l hl using ex
  refine ⟨l, fun x η hη => ?_⟩
  obtain ⟨j, hj⟩ := hu.exists_dist_lt (⟨f x, x, rfl⟩ : Set.range f) hη
  have h1 : dist (f x) (f (l j)) < η := by rw [hl]; exact hj
  refine ⟨j, fun i => ?_⟩
  have h2 := (dist_le_pi_dist (f x) (f (l j)) i).trans h1.le
  rwa [Real.dist_eq, abs_sub_comm] at h2
end Noise

/-! ### The short statement -/

section Short
variable {k 𝒳 Ω : Type*} [Fintype k] [DecidableEq k] [Nonempty k] [Nonempty 𝒳] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ} {v p ε : ℝ} {θ : k → ℝ} {M : ℕ}

/-- What there is to learn in `N` episodes, in units of log det: `d` numbers, features of length at most 1, noise `v`. -/
noncomputable def lessons (k : Type*) [Fintype k] (v : ℝ) (N : ℕ) : ℝ := Fintype.card k * Real.log (1 + N / (Fintype.card k * v))

lemma room_one (hv : 0 < v) (N : ℕ) : room v 1 N (1 : Matrix k k ℝ) = lessons k v N := by
  have : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  simp only [room, lessons, det_one, Real.log_one, zero_add, inv_one, trace_one]
  congr 2; field_simp

/-- **Without noise, one rule for all worlds.** `c` is the rule: from what is saved (`b x`: how long plan `x` takes to build now), the episode and its memory it takes a plan. It is fixed before `θ`; `C` bounds `θ ⬝ᵥ θ`. In every world it has a life, and in each of its lives nobody who is paid in each episode at most what some plan's find pays is paid more in all,
but for the learning term and `p M` for each phase. `B w s x`: how long it takes to build plan `x` from what is saved in episode `s`, after the course `w`. -/
theorem finds_exact (f : 𝒳 → k → ℝ) {B : (ℕ → Option 𝒳) → ℕ → 𝒳 → ℕ} (hB : ∀ s w w', (∀ u < s, w u = w' u) → B w s = B w' s) (hM : ∀ w s x, B w s x ≤ M) {C : ℝ} (hv : 0 < v) (hε : 0 < ε) (hp0 : 0 ≤ p) (hf : ∀ x, f x ⬝ᵥ f x ≤ 1) (N : ℕ) :
    ∃ c : (𝒳 → ℕ) → ℕ → Matrix k k ℝ → (k → ℝ) → 𝒳, (∀ b s P S x, worth f (fun _ => b) √C p N s P S x ≤ worth f (fun _ => b) √C p N s P S (c b s P S) + ε) ∧
      ∀ θ : k → ℝ, θ ⬝ᵥ θ ≤ C → (∀ x, 0 ≤ f x ⬝ᵥ θ ∧ f x ⬝ᵥ θ ≤ p) →
        (∃ w, Life f (B w) v 1 1 0 (fun s => c (B w s) s) w fun t => shows f (w t) ⬝ᵥ θ) ∧
        ∀ w, Life f (B w) v 1 1 0 (fun s => c (B w s) s) w (fun t => shows f (w t) ⬝ᵥ θ) → ∀ r : ℕ → ℝ, (∀ t < N, ∃ x, r t ≤ f x ⬝ᵥ θ) →
          ∑ t ∈ range N, r t ≤ ∑ t ∈ range N, shows f (w t) ⬝ᵥ θ + 2 * √C * √(N * (Real.exp 1 * ((v + 1) * lessons k v N))) + (p * M + ε) * (lessons k v N + 1) := by
  choose c hc using fun (b : 𝒳 → ℕ) s P S => near_ex (β := √C) (N := N) f (fun _ => b) hp0 hε s P S
  refine ⟨c, hc, fun θ hC hθ => ⟨life_exists (v := v) (ℓ := 1) (P0 := 1) (S0 := 0) f hB hv PosDef.one c fun _ o => shows f o ⬝ᵥ θ, fun w life r hr => ?_⟩⟩
  have h := finds (N := N) hv PosDef.one one_pos (Real.sqrt_nonneg _) hε.le (fun x => (hθ x).1) (fun x => (hθ x).2) (fun s => hc (B w s) s) life
    (fun s hs y => (sure_exact hv PosDef.one (fun t => shows f (w t)) N s hs y).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (by simpa [Belief.energy] using hC)) (Real.sqrt_nonneg _))) (X := 1) (fun x => by simpa using hf x) zero_le_one zero_le_one hf (hM w) hr
  rwa [room_one hv, div_one] at h

/-- **With noise.** An episode at the find of plan `x` pays `f x ⬝ᵥ θ` in the mean, between 0 and `p`; the draws are normal with variance `v`, or bounded, or anything with such tails (`Tame`). The list `l` of plans is fixed before the world, and the rule `choose` is a function of its memory, what is saved and the episode. It has a life for each course of the noise,
and with chance `1 - δ` each such life keeps the same bound, in mean pay. `C` bounds `θ ⬝ᵥ θ`; `ε` is as small as wanted. -/
theorem finds_noisy (f : 𝒳 → k → ℝ) {B : (ℕ → Option 𝒳) → ℕ → 𝒳 → ℕ} (hB : ∀ s w w', (∀ u < s, w u = w' u) → B w s = B w' s) (hM : ∀ w s x, B w s x ≤ M) {C δ : ℝ} (hv : 0 < v) (hε : 0 < ε) (hδ : 0 < δ) (hp0 : 0 ≤ p) (hf : ∀ x, f x ⬝ᵥ f x ≤ 1) (N : ℕ) :
    let J := lessons k v N; let β := √(C + J + 2 * Real.log (1 / δ))
    ∃ l : ℕ → 𝒳, ∀ (θ : k → ℝ) (pay : Ω → ℕ → 𝒳 → ℝ), θ ⬝ᵥ θ ≤ C → (∀ x, 0 ≤ f x ⬝ᵥ θ ∧ f x ⬝ᵥ θ ≤ p) → (∀ t x, Measurable[ℱ (t + 1)] fun ω => pay ω t x) → (∀ t x, Tame Pr (ℱ t) v (fun _ => f x ⬝ᵥ θ) fun ω => pay ω t x) →
      let Agent := fun (w : Ω → ℕ → Option ℕ) => ∀ ω, let b := fun s j => B (fun u => (w ω u).map l) s (l j); Life (f ∘ l) b v 1 1 0 (choose (f ∘ l) b β p N ε) (w ω) fun t => seen (fun ω t j => pay ω t (l j)) ω t (w ω t)
      (∃ w, Agent w) ∧ ∀ w, Agent w →
        Pr {ω | ¬ ∀ r : ℕ → ℝ, (∀ t < N, ∃ x, r t ≤ f x ⬝ᵥ θ) → ∑ t ∈ range N, r t ≤ ∑ t ∈ range N, shows (f ∘ l) (w ω t) ⬝ᵥ θ + 2 * β * √(N * (Real.exp 1 * ((v + 1) * J))) + (p * M + ε) * (J + 1)} ≤ ENNReal.ofReal δ := by
  intro J β
  obtain ⟨l, hl⟩ := listing f
  refine ⟨l, fun θ pay hC hθ mpay tame => ?_⟩
  intro Agent
  have h0 := fun x => (hθ x).1
  have hp := fun x => (hθ x).2
  let B' : (ℕ → Option ℕ) → ℕ → ℕ → ℕ := fun w s j => B (fun u => (w u).map l) s (l j)
  have hB' : ∀ s w w', (∀ u < s, w u = w' u) → B' w s = B' w' s := fun s w w' h => funext fun j => congrFun (hB s _ _ fun u hu => by rw [h u hu]) (l j)
  refine ⟨?_, fun w life => ?_⟩
  · choose w life using fun ω => life_exists (v := v) (ℓ := 1) (P0 := 1) (S0 := 0) (f ∘ l) hB' hv PosDef.one (fun b => choose (f ∘ l) (fun _ => b) β p N ε) fun t o => seen (fun ω t j => pay ω t (l j)) ω t o
    exact ⟨w, life⟩
  refine le_trans (measure_mono fun ω hω => ?_) (sure_noisy (N := N) (θ := θ) (β := β) (Λ := 1) hB' hv PosDef.one hp0 hε zero_le_one (fun j => hf (l j)) hδ
    (Real.sqrt_le_sqrt (by rw [room_one hv, show Belief.energy (1 : Matrix k k ℝ) 0 θ = θ ⬝ᵥ θ by simp [Belief.energy]]; change _ ≤ C + lessons k v N + _; linarith)) (fun t j => mpay t (l j)) (fun t j => tame t (l j)) life)
  intro sure
  refine hω fun r hr => le_of_forall_pos_le_add fun η hη => ?_
  -- for each plan there is one on the list that pays nearly the same
  have c0 : 0 ≤ ∑ i, |θ i| := sum_nonneg fun _ _ => abs_nonneg _
  have h := finds (r := fun t => r t - η / (N + 1)) (N := N) hv PosDef.one one_pos (Real.sqrt_nonneg _) hε.le (fun j => h0 (l j)) (fun j => hp (l j)) (choose_near hp0 hε) (life ω) sure (X := 1) (fun j => by simpa using hf (l j)) zero_le_one zero_le_one (fun j => hf (l j)) (fun s j => hM _ s (l j)) fun t ht => by
    obtain ⟨x, hx⟩ := hr t ht
    obtain ⟨j, hj⟩ := hl x (η / ((N + 1) * (∑ i, |θ i| + 1))) (by positivity)
    refine ⟨j, ?_⟩
    have h1 : |(f (l j) - f x) ⬝ᵥ θ| ≤ η / ((N + 1) * (∑ i, |θ i| + 1)) * ∑ i, |θ i| := by
      rw [dotProduct, mul_sum]
      exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => by rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hj i) (abs_nonneg _))
    have h2 : η / ((N + 1) * (∑ i, |θ i| + 1)) * ∑ i, |θ i| ≤ η / (N + 1) := by
      rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [mul_pos hη (by positivity : (0 : ℝ) < N + 1)]
    have h3 := (abs_le.1 (h1.trans h2)).1
    rw [sub_dotProduct] at h3
    change r t - η / (N + 1) ≤ f (l j) ⬝ᵥ θ
    linarith
  rw [room_one hv, div_one, sum_sub_distrib, sum_const, card_range, nsmul_eq_mul] at h
  have h4 : (N : ℝ) * (η / (N + 1)) ≤ η := by
    rw [mul_div_assoc', div_le_iff₀ (by positivity)]; nlinarith
  change _ ≤ ∑ t ∈ range N, shows (f ∘ l) (w ω t) ⬝ᵥ θ + 2 * β * √(N * (Real.exp 1 * ((v + 1) * lessons k v N))) + (p * M + ε) * (lessons k v N + 1) at h
  change _ ≤ ∑ t ∈ range N, shows (f ∘ l) (w ω t) ⬝ᵥ θ + 2 * β * √(N * (Real.exp 1 * ((v + 1) * lessons k v N))) + (p * M + ε) * (lessons k v N + 1) + η
  linarith
end Short

/-! ### Building cannot be avoided -/

section Unknown
variable {A : Type*} [Fintype A] {M : ℕ}

/-- What a rule has done and been paid, newest first. -/
def lived (pay : List A → A → ℝ) (R : List (A × ℝ) → A) : ℕ → List (A × ℝ)
  | 0 => []
  | t + 1 => (R (lived pay R t), pay ((lived pay R t).map Prod.fst) (R (lived pay R t))) :: lived pay R t

/-- Want `good` pays 1 once it was practised `M` times. All else pays nothing. -/
noncomputable def hidden (M : ℕ) (good : A) (H : List A) (a : A) : ℝ := if a = good ∧ M ≤ H.count a then 1 else 0

lemma count_all (l : List A) : ∑ a, l.count a = l.length := by
  induction l with
  | nil => simp
  | cons b l ih => simp only [List.count_cons, sum_add_distrib, ih, List.length_cons]; simp

lemma lived_count (pay : List A → A → ℝ) (R : List (A × ℝ) → A) (a : A) {i j : ℕ} (h : i ≤ j) : ((lived pay R i).map Prod.fst).count a ≤ ((lived pay R j).map Prod.fst).count a :=
  monotone_nat_of_le_succ (f := fun i => ((lived pay R i).map Prod.fst).count a) (fun n => by simp only [lived, List.map_cons, List.count_cons]; omega) h

/-- **Building cannot be avoided.** `K` wants, one of them pays after `M` practices, and only this one is not known. Any rule, whatever it computes from all it has done and seen, is paid at most `N - K M` for some good want, while one that is told it makes `N - M`. So `(K - 1) M` are lost: a building for each want but one.
How often each want was practised can be read off the record and brings the pay nearer by the same step each time. So signs of progress that are foretold without error do not help either, as long as it is not known what the progress is worth. -/
theorem building_needed [Nonempty A] (M : ℕ) (R : List (A × ℝ) → A) {N : ℕ} (hN : Fintype.card A * M ≤ N) :
    ∃ good, ((lived (hidden M good) R N).map Prod.snd).sum ≤ (N : ℝ) - Fintype.card A * M ∧ (N : ℝ) - M ≤ total (hidden M good) (fun _ => good) N := by
  set T := Fintype.card A * M
  let null : List A → A → ℝ := fun _ _ => 0
  have len : ∀ t, ((lived null R t).map Prod.fst).length = t := fun t => by
    induction t with
    | zero => rfl
    | succ t ih => rw [lived, List.map_cons, List.length_cons, ih]
  obtain ⟨good, few⟩ : ∃ good, ((lived null R T).map Prod.fst).count good ≤ M := by
    by_contra hc
    simp only [not_exists, not_le] at hc
    have h1 := sum_lt_sum_of_nonempty (univ_nonempty (α := A)) fun a _ => hc a
    rw [count_all, len, sum_const, card_univ, smul_eq_mul] at h1
    exact lt_irrefl _ h1
  have same : ∀ t ≤ T, lived (hidden M good) R t = lived null R t := fun t => by
    induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      have h1 := ih (by omega)
      have h2 : hidden M good ((lived null R t).map Prod.fst) (R (lived null R t)) = 0 := by
        refine ite_eq_right fun ⟨e, hM⟩ => ?_
        have h3 := lived_count null R good ht
        rw [e] at hM
        simp only [lived, List.map_cons, List.count_cons, e, beq_self_eq_true, ite_true] at h3
        omega
      rw [lived, h1, h2, lived]
  refine ⟨good, ?_, ?_⟩
  · have key : ∀ n, ((lived (hidden M good) R (T + n)).map Prod.snd).sum ≤ (n : ℝ) := fun n => by
      induction n with
      | zero =>
        rw [add_zero, same T le_rfl]
        have : ∀ t, ((lived null R t).map Prod.snd).sum = 0 := fun t => by
          induction t with
          | zero => rfl
          | succ t ih => rw [lived, List.map_cons, List.sum_cons, ih]; simp [null]
        rw [this]; simp
      | succ n ih =>
        rw [← add_assoc, lived, List.map_cons, List.sum_cons]
        have : ∀ H a, hidden M good H a ≤ 1 := fun H a => by unfold hidden; split_ifs <;> norm_num
        push_cast; linarith [this ((lived (hidden M good) R (T + n)).map Prod.fst) (R (lived (hidden M good) R (T + n)))]
    obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le hN
    refine (key n).trans (le_of_eq ?_)
    push_cast [T]; ring
  · have h1 : ∀ n : ℕ, (n : ℝ) - M ≤ total (hidden M good) (fun _ => good) n := fun n => by
      induction n with
      | zero => simp [total]
      | succ n ih =>
        have h2 : total (hidden M good) (fun _ => good) (n + 1) = total (hidden M good) (fun _ => good) n + if M ≤ n then 1 else 0 := by
          rw [total, sum_range_succ, ← total, record_const]; congr 1
          simp [hidden]
        rw [h2]; push_cast
        by_cases h : M ≤ n
        · rw [ite_eq_left h]; linarith
        · have h3 : (n : ℝ) + 1 ≤ M := by exact_mod_cast (not_le.1 h)
          have h4 : 0 ≤ total (hidden M good) (fun _ => good) n := sum_nonneg fun t _ => by unfold hidden; split_ifs <;> norm_num
          rw [ite_eq_right h]; linarith
    exact h1 N

/-- The plan `(H, a)`: practise the wants of `H`, then live by `a`. It shows a feature of its want once this was practised `M` times. -/
noncomputable def mark (M : ℕ) (x : List A × A) : A → ℝ := if M ≤ x.1.count x.2 then Pi.single x.2 1 else 0

lemma mark_pay (M : ℕ) (good : A) (x : List A × A) : mark M x ⬝ᵥ Pi.single good 1 = hidden M good x.1 x.2 := by
  obtain ⟨H, a⟩ := x
  by_cases h : M ≤ H.count a
  · rw [mark, ite_eq_left h, single_dotProduct, one_mul]
    simp [hidden, h, Pi.single_apply]
  · simp [mark, hidden, h]

/-- **The same world, by the rule.** Its plans are all records of at most `M` practices with a want to live by. One rule `c`, fixed before it is known which want is good, that takes a plan worth most to within `ε`. Whichever is good, it has a life, and each of its lives loses at most `M` for each of about `K log (N / (K v))` phases, and the learning term, where `(K - 1) M` cannot be avoided. So the number of buildings is right but for the logarithm. -/
theorem hidden_found [Nonempty A] (M : ℕ) {v ε : ℝ} (hv : 0 < v) (hε : 0 < ε) (N : ℕ) :
    let 𝒳 := {x : List A × A // x.1.length ≤ M}; let f := fun x : 𝒳 => mark M x.1; let b := fun x : 𝒳 => x.1.1.length
    ∃ c : ℕ → Matrix A A ℝ → (A → ℝ) → 𝒳, (∀ s P S x, worth f (fun _ => b) 1 1 N s P S x ≤ worth f (fun _ => b) 1 1 N s P S (c s P S) + ε) ∧
      ∀ good, let paid := fun (w : ℕ → Option 𝒳) t => (w t).elim 0 fun x => hidden M good x.1.1 x.1.2
        (∃ w, Life f (fun _ => b) v 1 1 0 c w (paid w)) ∧ ∀ w, Life f (fun _ => b) v 1 1 0 c w (paid w) →
          (N : ℝ) ≤ ∑ t ∈ range N, paid w t + 2 * √(N * (Real.exp 1 * ((v + 1) * lessons A v N))) + (M + ε) * (lessons A v N + 1) := by
  intro 𝒳 f b
  have : Nonempty 𝒳 := ⟨⟨([], Classical.arbitrary A), by simp⟩⟩
  obtain ⟨c, hc, h⟩ := finds_exact (C := 1) (p := 1) (N := N) (M := M) f (B := fun _ _ => b) (fun _ _ _ _ => rfl) (fun _ _ x => x.2) hv hε zero_le_one fun x => by simp only [f]; unfold mark; split_ifs <;> simp
  rw [Real.sqrt_one] at hc
  refine ⟨c b, hc b, fun good => ?_⟩
  intro paid
  have e : ∀ w : ℕ → Option 𝒳, (fun t => shows f (w t) ⬝ᵥ Pi.single good 1) = paid w := fun w => funext fun t => by
    simp only [paid]
    cases w t with
    | none => simp [shows]
    | some x => exact mark_pay M good x.1
  obtain ⟨h1, h2⟩ := h (Pi.single good 1) (by simp) fun x => by simp only [f]; rw [mark_pay]; unfold hidden; split_ifs <;> norm_num
  simp only [e] at h1 h2
  refine ⟨h1, fun w life => ?_⟩
  have h3 := h2 w life (fun _ => 1) fun _ _ => ⟨⟨(List.replicate M good, good), by simp⟩, by simp only [f]; rw [mark_pay]; simp [hidden]⟩
  have e' := fun t => congrFun (e w) t
  simpa [e'] using h3
end Unknown

end Finds
end Bamdp

#print axioms Bamdp.Finds.finds
#print axioms Bamdp.Finds.finds_priced
#print axioms Bamdp.Finds.life_exists
#print axioms Bamdp.Finds.sure_noisy
#print axioms Bamdp.Finds.finds_exact
#print axioms Bamdp.Finds.finds_noisy
#print axioms Bamdp.Finds.building_needed
#print axioms Bamdp.Finds.hidden_found
