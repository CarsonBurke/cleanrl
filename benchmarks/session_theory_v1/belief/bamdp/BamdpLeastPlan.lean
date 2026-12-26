import BamdpKeepLiving

/-!
# How near an agent is to any other, read off what its own life pays for being told

The body in episodes and the exact normal belief of `PricedEpisodes`: moves known, pay `φ · v` and normal chance, a way held through an episode. No draws, no imagined worlds. All losses are in the mean over the belief at the start, `V` for the agent looked at, `V'` for any other that acts on its record.

**In short.** Asked: is the least plan the Bayes-adaptive value, up to a factor `κ b`, `κ` how unevenly the best pay bends, `b` how much the telling of a way moves with the mean? Not so: where the best pay bends everywhere there is no finite `b` (`never_both`). It goes without `b`. If along each life of the agent its price is paid (`Paid`, with `λ`), then `V ≤ 5 κ (1 + λ κ) V' + 2 · (what the agent gives away by its own mean)`, for any body whose best pay bends everywhere (`Bends`), any belief, any `N`, and any other agent that holds a way through each episode (`near_bayes`). Bounded keys, bounded acts or finitely many ways are out: there `g = 0` (`bounded_flat`, `finite_flat` in `review/untilwrong/UntilWrongLeastPlan.lean`). A chain of places meets it with `κ = 1`, `λ = 1`. There one ask and then the mean is within a constant of any agent, at beliefs that are wide along two axes or more (`chain_within`).

**1. Why no `b`.**
* `never_both`: if the best pay bends everywhere at least by `Σ g gᵀ`, and the best ways tell no more than one `T₀` at all means, then `g = 0`. The keys of the best way are the slope of the best pay, and that grows without end. So "the telling of a way about the mean is the same at every mean" holds in no body whose best pay bends everywhere and that has something to learn, and the exact case, factor 1, is empty.
* What the best place tells is `F w` instead, and `Δ w u o` is what a way tells beside it (`Beside`). `F` falls out: the agent's own acts tell it too, up to their `Δ`. With sure moves `Δ` is there by itself (`beside_best`). With chance in the course it has to be shown for each course.

**2. What takes its place.**
* `by_test`: what any agent loses at least, by any test `Z` that may hang on the world. Both sides of 3 come from it or from its proof.
* `Paid`: in each life, for each episode and each way: what the way tells beside the best place, by the falls (`P_t⁻¹ D P_t⁻¹ / 2`) at what was known LATER IN THAT LIFE, is worth at most `λ` times what the way loses. The price is at what is known after the asking. That is what keeps it from running off where acts are free (`free_runs_off` in `review/untilwrong/UntilWrongPriced.lean`): if too little was asked, the later falls are great and `λ` is too.
* `near_bayes`: as above. `near_bayes_paying`: if moreover what the agent gives away is at most `b` times what it doesn't know, summed over the life, then within `5 (κ + b) (1 + λ (κ + b))` and nothing beside. `asking_pays`: that is so if each way costs by the mean at most `b` times what its telling is worth by the falls it goes on to meet.
* So: ask while it is worth its cost, and don't stop while more would be. An agent for which both hold up to constants is Bayes-optimal up to a constant. No round body, no even belief, no log, no `shown`, no mixing of ways, nothing about telling in the mean over courses: it goes life by life. With sure moves nothing is asked of the course. With chance in it the courses of a best way must tell alike, by the falls, within 4, or `Paid` holds for nobody (`courses_alike`, `coin_none`, same review). The term beside can hide any loss (`given_hides`); if at most a quarter of the loss is given away it falls out: `10 κ (1 + λ κ)` (`quarter_given`).

**3. A chain** (`chain`). `S` acts an episode, each a move `u s` in `k` directions at the cost `ρ |u s|² / 2`; each place on the way is paid by `x · v` and chance `Y`. `d` directions, `θ = Σ_s (S - s)² / ρ`, the best pay is `θ |v|² / 2`.
* `chain_paid`: if from the second episode on every direction is known `a` at least, `λ = N θ S² / (ρ a² Y²)`. It is 1 at `a = enough = S √(N θ ρ) / (Y ρ)`.
* `chain_by_mean`: where all is known `p` from the start, living by the mean alone is within `5 (1 + (enough / p)²)`.
* `chain_loses`: `probe` steps aside in its first episode, at `d` of the first `4 d` moves, as much as brings `enough`; then it lives by the mean. From ANY belief and mean, for any `N`, `S ≥ 4 d`: `V ≤ 10 V' + 5 d Y S √(N θ ρ)`. Where the mean stands doesn't matter: the best moves lie on a line in `s`, and third differences of places don't see it.
* `chain_floor`: known at most `enough / 2` along the axes `J`: any agent loses `(|J| - 1) Y √(N θ ρ) / (4 S)` at least. `chain_within`: so with `|J| ≥ 2`, `V ≤ (10 + 40 (d / |J|) S²) V'`. In it are no noise, no cost of moves, no mean, no belief, no `N`.

**The edge.**
* Corners are out by `Bends`; whether `κ` is needed isn't shown. With a corner there is no constant between schedules and agents that go by their answers: `no_constant` in `BamdpAdapting`, `√N` against `N^(1/3)`. The certainty loss there hangs on where the mean is, and not only on what is known. `quarter` in `review/untilwrong/UntilWrongLinearFloor.lean` is of the same kind. Bounded ways have corners, or a best pay that doesn't bend far out.
* One wide axis, or one direction. Then the best place may tell all by itself, `chain_floor` is empty, and only `chain_loses` is left, with the dearth beside it.
* Narrow and wide axes at odds with the belief's own directions: `chain_floor` is by axes. It isn't shown for any two directions.

What it does not say.
* It isn't how to find an agent whose price is paid. `Paid` is a property to be checked, over all lives, and in general it can't be read off a body.
* It isn't shown that each body has such an agent, nor that the least plan, or choosing it anew each episode, is one. So "the least plan is the Bayes-adaptive value up to a constant" is proved for the chain, where a plan of one ask does it, and not in general.
* `probe`'s steps aside are put in by hand, for this chain. It is there to show that the theorem isn't empty and that the floor is reached. It isn't what to build.
* The `S²` in `chain_within` can go: asking by a slow sway is within `10 + 10240 d³ / |J|` for every `S ≥ 4 d` (`slow_within`, same review). No constant is the best one.
* Pay is linear in the keys, the chance normal and of known size, moves known.
* Kin, from memory, not looked up: the dual of a design problem as a floor for sequential designs; van Trees; `√N` floors for linear-quadratic control. No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace LeastPlan
open Gaussian PricedEpisodes KeepLiving

/-! ### Something counted at every episode of a life -/

section Count
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) {f g : ℕ → (k → ℝ) → H → ℝ≥0∞} {σ : ℕ → H → U}

/-- `f`, counted at each episode of a life by `σ` in the world `w`, in the mean over its chances. `f m`: at the episode with `m` left after it. -/
noncomputable def count (f : ℕ → (k → ℝ) → H → ℝ≥0∞) (σ : ℕ → H → U) : ℕ → (k → ℝ) → H → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, w, h => f n w h + ∑ o, ENNReal.ofReal (B.p (σ n h) o) * B.tell M (count f σ n) (σ n h) o L w h

lemma lose_count (top : (k → ℝ) → ℝ) (n) : B.lose M top σ n = count B M (fun m w h => ENNReal.ofReal (top w - B.pay w (σ m h))) σ n := by
  induction n with
  | zero => rfl
  | succ n ih => funext w h; rw [Body.lose, ih]; rfl

lemma count_meas (hf : ∀ n, Measurable fun p : (k → ℝ) × H => f n p.1 p.2) (hσ : ∀ n, Measurable (σ n)) (n) : Measurable fun p : (k → ℝ) × H => count B M f σ n p.1 p.2 := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    have m1 : Measurable fun p : (k → ℝ) × H => σ n p.2 := (hσ n).comp measurable_snd
    exact (hf n).add (Finset.measurable_sum _ fun o _ => ((B.mp o).comp m1).ennreal_ofReal.mul ((B.tell_meas M ih o L).comp (m1.prodMk measurable_id)))

lemma tell_both {f g : (k → ℝ) → H → ℝ≥0∞} (hf : Measurable fun p : (k → ℝ) × H => f p.1 p.2) (u o l) : ∀ w h, B.tell M (fun w h => f w h + g w h) u o l w h = B.tell M f u o l w h + B.tell M g u o l w h := by
  induction l with
  | zero => exact fun _ _ => rfl
  | succ l ih =>
    intro w h
    simp only [Body.tell, ih, mul_add]
    exact lintegral_add_left ((nrm_meas _).mul ((B.tell_at M hf u o l).comp (measurable_const.prodMk (M.nx_meas _ h)))) _

lemma count_add (hf : ∀ n, Measurable fun p : (k → ℝ) × H => f n p.1 p.2) (hσ : ∀ n, Measurable (σ n)) (n) : count B M (fun m w h => f m w h + g m w h) σ n = fun w h => count B M f σ n w h + count B M g σ n w h := by
  induction n with
  | zero => funext w h; simp [count]
  | succ n ih =>
    funext w h
    simp only [count, ih, tell_both B M (count_meas B M hf hσ n), mul_add, sum_add_distrib]; ring

lemma count_mul (hf : ∀ n, Measurable fun p : (k → ℝ) × H => f n p.1 p.2) (hσ : ∀ n, Measurable (σ n)) (c : ℝ≥0∞) (n) : count B M (fun m w h => c * f m w h) σ n = fun w h => c * count B M f σ n w h := by
  induction n with
  | zero => funext w h; simp [count]
  | succ n ih =>
    funext w h
    simp only [count, ih, B.tell_mul M (count_meas B M hf hσ n), mul_add, mul_sum, mul_left_comm c]

lemma count_mean (hf : ∀ n, Measurable fun p : (k → ℝ) × H => f n p.1 p.2) (hσ : ∀ n, Measurable (σ n)) (n h) :
    ∫⁻ w, M.bel h w * count B M f σ (n + 1) w h = (∫⁻ w, M.bel h w * f n w h) + after B M (count B M f σ n) h (σ n h) := by
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have m1 : ∀ o, Measurable fun w => M.bel h w * B.tell M (count B M f σ n) (σ n h) o L w h := fun o => (M.bel_meas h).mul ((B.tell_at M (count_meas B M hf hσ n) (σ n h) o L).comp mh)
  have m0 : Measurable fun w => M.bel h w * f n w h := (M.bel_meas h).mul ((hf n).comp mh)
  simp only [count, after, mul_add, mul_sum, mul_left_comm (M.bel h _) (ENNReal.ofReal (B.p _ _))]
  rw [lintegral_add_left m0, lintegral_finsetSum _ fun o _ => (m1 o).const_mul _]
  exact congrArg _ (Finset.sum_congr rfl fun o _ => lintegral_const_mul _ (m1 o))

/-- What is no more in the mean at each episode is no more over the life. -/
lemma count_le (hY : 0 < Y) (hf : ∀ n, Measurable fun p : (k → ℝ) × H => f n p.1 p.2) (hg : ∀ n, Measurable fun p : (k → ℝ) × H => g n p.1 p.2) (hσ : ∀ n, Measurable (σ n))
    (h1 : ∀ n h, ∫⁻ w, M.bel h w * f n w h ≤ ∫⁻ w, M.bel h w * g n w h) (n) : ∀ h, ∫⁻ w, M.bel h w * count B M f σ n w h ≤ ∫⁻ w, M.bel h w * count B M g σ n w h := by
  induction n with
  | zero => exact fun h => le_rfl
  | succ n ih =>
    intro h
    rw [count_mean B M hf hσ, count_mean B M hg hσ]
    exact add_le_add (h1 n h) (after_mono B M hY (count_meas B M hf hσ n) (count_meas B M hg hσ n) h _ ih)

/-- A record that the acts of an episode can lead to. -/
def Goes (u : U) (o : O) : ℕ → H → H → Prop
  | 0, h, h' => h' = h
  | l + 1, h, h' => ∃ y, Goes u o l (M.nx h (B.key l u o) y) h'

lemma goes_told (hY : 0 < Y) (u o l) : ∀ h h', Goes B M u o l h h' → (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y l u o := by
  induction l with
  | zero => rintro h _ rfl; simp [Body.told]
  | succ l ih =>
    rintro h h' ⟨y, hy⟩
    have hY2 : 0 < Y ^ 2 := by positivity
    rw [ih _ _ hy, M.C_nx, Belief.stepP_inv hY2 (M.pos h), Body.told_succ]; abel

lemma goes_some (u o l) : ∀ h, ∃ h', Goes B M u o l h h' := by
  induction l with
  | zero => exact fun h => ⟨h, rfl⟩
  | succ l ih => exact fun h => (ih (M.nx h (B.key l u o) 0)).imp fun _ h => ⟨0, h⟩

lemma tell_goes (u o l) {f g : (k → ℝ) → H → ℝ≥0∞} (w) : ∀ h, (∀ h', Goes B M u o l h h' → f w h' ≤ g w h') → B.tell M f u o l w h ≤ B.tell M g u o l w h := by
  induction l with
  | zero => exact fun h hb => hb h rfl
  | succ l ih => exact fun h hb => lintegral_mono fun y => mul_le_mul_right (ih _ fun h' hh => hb h' ⟨y, hh⟩) _

lemma tell_same (hY : 0 < Y) (u o) (c : ℝ≥0∞) (l) : ∀ (w : k → ℝ) (h : H), B.tell M (fun _ _ => c) u o l w h = c := by
  induction l with
  | zero => exact fun _ _ => rfl
  | succ l ih => intro w h; simp only [Body.tell, ih, nrm]; exact nrm_times (by positivity) _ _

/-- **A life** by `σ`, `n` episodes from the record `h`: `r m` is the record at the episode with `m` left after it. -/
def Life (σ : ℕ → H → U) : ℕ → H → (ℕ → H) → Prop
  | 0, _, _ => True
  | n + 1, h, r => r n = h ∧ ∃ o h', 0 < B.p (σ n h) o ∧ Goes B M (σ n h) o L h h' ∧ Life σ n h' r

/-- What holds of every life, holds in the mean over lives. -/
lemma count_lives (hY : 0 < Y) (w : k → ℝ) (X : ℝ≥0∞) (n) : ∀ (a b : ℝ≥0∞) (h : H), (∀ r, Life B M σ n h r → a + ∑ m ∈ range n, f m w (r m) ≤ X + b + ∑ m ∈ range n, g m w (r m)) →
    a + count B M f σ n w h ≤ X + b + count B M g σ n w h := by
  induction n with
  | zero => intro a b h hr; simpa [count] using hr (fun _ => h) trivial
  | succ n ih =>
    intro a b h hr
    set u := σ n h with hu
    have h1 : ∀ o, 0 < B.p u o → a + f n w h + B.tell M (count B M f σ n) u o L w h ≤ X + (b + g n w h) + B.tell M (count B M g σ n) u o L w h := fun o ho => by
      have e : ∀ (F : (k → ℝ) → H → ℝ≥0∞) (c : ℝ≥0∞), c + B.tell M F u o L w h = B.tell M (fun w h => F w h + c) u o L w h := fun F c => by rw [B.tell_add M hY (fun _ => c), add_comm]
      rw [e, e]
      refine tell_goes B M u o L w h fun h' hh => ?_
      rw [add_comm _ (a + _), add_comm _ (X + _)]
      refine ih _ _ h' fun r hl => ?_
      -- the life goes on from `h'`
      have hl' : Life B M σ (n + 1) h (Function.update r n h) := ⟨by simp, o, h', ho, hh, by
        have : ∀ m h' r, m ≤ n → Life B M σ m h' r → Life B M σ m h' (Function.update r n h) := fun m => by
          induction m with
          | zero => exact fun _ _ _ _ => trivial
          | succ m ihm =>
            rintro h' r hm ⟨e, o, h'', h1, h2, h3⟩
            exact ⟨by rw [Function.update_of_ne (by omega)]; exact e, o, h'', h1, h2, ihm _ _ (by omega) h3⟩
        exact this n h' r le_rfl hl⟩
      have h2 := hr _ hl'
      rw [sum_range_succ, sum_range_succ] at h2
      have e2 : ∀ F : ℕ → (k → ℝ) → H → ℝ≥0∞, ∑ m ∈ range n, F m w (Function.update r n h m) = ∑ m ∈ range n, F m w (r m) := fun F =>
        Finset.sum_congr rfl fun m hm => by rw [Function.update_of_ne (by have := mem_range.1 hm; omega)]
      rw [e2, e2, Function.update_self] at h2
      calc _ = a + (∑ m ∈ range n, f m w (r m) + f n w h) := by ring
        _ ≤ _ := h2
        _ = _ := by ring
    have h2 : ∀ (c : ℝ≥0∞) (F : O → ℝ≥0∞), c + ∑ o, ENNReal.ofReal (B.p u o) * F o = ∑ o, ENNReal.ofReal (B.p u o) * (c + F o) := fun c F => by
      simp only [mul_add, sum_add_distrib, ← sum_mul, chances, one_mul]
    calc _ = a + f n w h + ∑ o, ENNReal.ofReal (B.p u o) * B.tell M (count B M f σ n) u o L w h := by rw [count, ← hu, add_assoc]
      _ ≤ X + (b + g n w h) + ∑ o, ENNReal.ofReal (B.p u o) * B.tell M (count B M g σ n) u o L w h := by
        rw [h2, h2]
        refine sum_le_sum fun o _ => ?_
        rcases (B.nn u o).eq_or_lt with h0 | h0
        · rw [← h0]; simp
        · exact mul_le_mul_right (h1 o h0) _
      _ = _ := by rw [count, ← hu]; ring
end Count

/-! ### Any agent against any test, and against a life that holds its own price -/

section Near
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}

/-- `top`, the best an episode can pay, bends everywhere by at least `Σ g gᵀ` and at most `κ` times that. -/
structure Bends (B : Body k U O L) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (κ : ℝ) : Prop where
  hκ : 1 ≤ κ
  mtop : Measurable top
  up : ∀ v u, B.pay v u ≤ top v
  low : ∀ m, ∃ x, ∀ v, top m + x ⬝ᵥ (v - m) + 1 / 2 * ∑ l, (g l ⬝ᵥ (v - m)) ^ 2 ≤ top v
  high : ∀ m, ∃ x, ∀ v, top v ≤ top m + x ⬝ᵥ (v - m) + κ * (1 / 2 * ∑ l, (g l ⬝ᵥ (v - m)) ^ 2)

/-- What an episode tells in the world `w`: what the best place there shows, `F w`, and what lies beside it, `Δ`, each within twice the other two. -/
structure Beside (B : Body k U O L) (Y : ℝ) (F : (k → ℝ) → Matrix k k ℝ) (Δ : (k → ℝ) → U → O → Matrix k k ℝ) : Prop where
  psd : ∀ w u o, (Δ w u o).PosSemidef
  more : ∀ w u o, Under (B.told Y L u o) ((2 : ℝ) • F w + (2 : ℝ) • Δ w u o)
  less : ∀ w u o, Under (F w) ((2 : ℝ) • B.told Y L u o + (2 : ℝ) • Δ w u o)

/-- What the acts of `u` lie beside those of `u₀`. -/
noncomputable def apart (B : Body k U O L) (Y : ℝ) (u₀ u : U) (o : O) : Matrix k k ℝ := ∑ l ∈ range L, (Y ^ 2)⁻¹ • vecMulVec (B.key l u o - B.key l u₀ o) (B.key l u o - B.key l u₀ o)

lemma form_sum {S : Type*} (s : Finset S) (z : S → k → ℝ) (c : ℝ) (y : k → ℝ) : y ⬝ᵥ (∑ i ∈ s, c • vecMulVec (z i) (z i)) *ᵥ y = c * ∑ i ∈ s, (z i ⬝ᵥ y) ^ 2 := by
  simp only [sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul, mul_sum]

lemma sum_psd {S : Type*} (s : Finset S) (z : S → k → ℝ) {c : ℝ} (hc : 0 ≤ c) : (∑ i ∈ s, c • vecMulVec (z i) (z i)).PosSemidef :=
  posSemidef_sum _ fun i _ => (by simpa using posSemidef_vecMulVec_self_star (z i) : (vecMulVec (z i) (z i)).PosSemidef).smul hc

/-- With sure moves there are always such: `F` by any way `u₀ w` that is taken as the best for `w`. -/
theorem beside_best (B : Body k U O L) (o₀ : O) (ho : ∀ o, o = o₀) (u₀ : (k → ℝ) → U) : Beside B Y (fun w => B.told Y L (u₀ w) o₀) (fun w u o => apart B Y (u₀ w) u o) where
  psd _ _ _ := sum_psd _ _ (by positivity)
  more w u o y := by
    obtain rfl := ho o
    simp only [apart, Body.told, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, form_sum, smul_eq_mul, sub_dotProduct]
    rw [mul_left_comm, mul_left_comm 2, ← mul_add, Finset.mul_sum (a := 2), Finset.mul_sum (a := 2), ← sum_add_distrib]
    exact mul_le_mul_of_nonneg_left (sum_le_sum fun l _ => by nlinarith [sq_nonneg (2 * (B.key l (u₀ w) o ⬝ᵥ y) - B.key l u o ⬝ᵥ y)]) (by positivity)
  less w u o y := by
    obtain rfl := ho o
    simp only [apart, Body.told, add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, form_sum, smul_eq_mul, sub_dotProduct]
    rw [mul_left_comm, mul_left_comm 2, ← mul_add, Finset.mul_sum (a := 2), Finset.mul_sum (a := 2), ← sum_add_distrib]
    exact mul_le_mul_of_nonneg_left (sum_le_sum fun l _ => by nlinarith [sq_nonneg (B.key l (u₀ w) o ⬝ᵥ y - 2 * (B.key l u o ⬝ᵥ y))]) (by positivity)

variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {κ lam ν s : ℝ} {F : (k → ℝ) → Matrix k k ℝ} {Δ : (k → ℝ) → U → O → Matrix k k ℝ} {σ σ' : ℕ → H → U} {N : ℕ}

local notation "sure" => PricedEpisodes.doubt

lemma doubt_meas : Measurable fun h => sure g (M.C h)⁻¹ := by
  have mi : Measurable fun h => ((M.C h)⁻¹)⁻¹ := meas_inv (meas_inv M.mC)
  have m1 : ∀ l, Measurable fun h => g l ⬝ᵥ ((M.C h)⁻¹)⁻¹ *ᵥ g l := fun l => meas_dot measurable_const (meas_mulVec mi measurable_const)
  exact (Finset.measurable_sum _ fun l _ => m1 l).const_mul _

lemma sure_nn (h) : 0 ≤ sure g (M.C h)⁻¹ := PricedEpisodes.doubt_nonneg (M.pos h).inv

/-- An episode costs any agent the certainty loss at least, beside what its way gives away by the mean. -/
lemma lacks_ge (R : Bends B top g κ) (hY : 0 < Y) (h u) : ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) u + sure g (M.C h)⁻¹) ≤ lacks B M top h u := by
  obtain ⟨x, hx⟩ := R.low (M.mean h)
  set m := M.mean h with hm
  set a := top m - B.pay m u with ha
  have a0 : 0 ≤ a := sub_nonneg.2 (R.up _ _)
  set z := x - B.keys u with hz
  have q4 : 0 ≤ (1 / 4 : ℝ) := by norm_num
  have g0 := fun l => form_nonneg (M.pos h) (g l)
  have c0 := form_nonneg (M.pos h) z
  have b := M.bel_meas h
  have mq : ∀ (x : k → ℝ) (b : ℝ), Measurable fun w : k → ℝ => ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) := fun x b => (((meas_dot measurable_const measurable_id).sub_const b).pow_const 2).ennreal_ofReal
  have bq : ∀ (x : k → ℝ) (b : ℝ), Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) := fun x c => b.mul (mq x c)
  have h1 : ∀ w, ENNReal.ofReal a + ENNReal.ofReal (1 / 4) * ENNReal.ofReal ((z ⬝ᵥ w - (z ⬝ᵥ m - 1)) ^ 2) + ∑ l, ENNReal.ofReal (1 / 2) * ENNReal.ofReal ((g l ⬝ᵥ w - g l ⬝ᵥ m) ^ 2) ≤
      ENNReal.ofReal (top w - B.pay w u) + ENNReal.ofReal (1 / 4) * ENNReal.ofReal ((z ⬝ᵥ w - (z ⬝ᵥ m + 1)) ^ 2) := fun w => by
    have h2 := hx w
    have h3 := R.up w u
    have h4 : top w - B.pay w u = top w - top m - x ⬝ᵥ (w - m) + a + z ⬝ᵥ (w - m) := by rw [ha, hz]; simp only [Body.pay, sub_dotProduct, dotProduct_sub]; ring
    simp only [dotProduct_sub] at h2 h4
    simp only [← ENNReal.ofReal_mul q4, ← ENNReal.ofReal_mul (show (0 : ℝ) ≤ 1 / 2 by norm_num)]
    rw [← ENNReal.ofReal_add a0 (by positivity), ← ENNReal.ofReal_sum_of_nonneg fun l _ => by positivity, ← ENNReal.ofReal_add (by positivity) (sum_nonneg fun l _ => by positivity), ← ENNReal.ofReal_add (by linarith) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [← mul_sum]; linarith
  have h2 : ENNReal.ofReal (a + sure g (M.C h)⁻¹) + ENNReal.ofReal (1 / 4 * (1 + z ⬝ᵥ M.C h *ᵥ z)) ≤ lacks B M top h u + ENNReal.ofReal (1 / 4 * (1 + z ⬝ᵥ M.C h *ᵥ z)) := by
    calc _ = ∫⁻ w, M.bel h w * (ENNReal.ofReal a + ENNReal.ofReal (1 / 4) * ENNReal.ofReal ((z ⬝ᵥ w - (z ⬝ᵥ m - 1)) ^ 2) + ∑ l, ENNReal.ofReal (1 / 2) * ENNReal.ofReal ((g l ⬝ᵥ w - g l ⬝ᵥ m) ^ 2)) := by
          simp only [mul_add (M.bel h _), mul_sum, mul_left_comm _ (ENNReal.ofReal (1 / 4)), mul_left_comm _ (ENNReal.ofReal (1 / 2))]
          rw [lintegral_add_right _ (Finset.measurable_sum _ fun l _ => (bq _ _).const_mul _), lintegral_add_right _ ((bq _ _).const_mul _), lintegral_mul_const _ b, M.bel_one, one_mul, lintegral_const_mul _ (bq _ _), lintegral_finsetSum _ fun l _ => (bq _ _).const_mul _]
          simp only [lintegral_const_mul _ (bq _ _), M.square hY]
          simp only [← hm, sub_self, ← ENNReal.ofReal_mul q4, ← ENNReal.ofReal_mul (show (0 : ℝ) ≤ 1 / 2 by norm_num)]
          rw [← ENNReal.ofReal_sum_of_nonneg fun l _ => by have := g0 l; positivity, ← ENNReal.ofReal_add a0 (by positivity), ← ENNReal.ofReal_add (by positivity) (sum_nonneg fun l _ => by have := g0 l; positivity), ← ENNReal.ofReal_add (add_nonneg a0 (sure_nn h)) (by positivity)]
          congr 1
          rw [PricedEpisodes.doubt, nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit), ← mul_sum]
          simp only [zero_pow (two_ne_zero), zero_add]; ring
      _ ≤ ∫⁻ w, M.bel h w * (ENNReal.ofReal (top w - B.pay w u) + ENNReal.ofReal (1 / 4) * ENNReal.ofReal ((z ⬝ᵥ w - (z ⬝ᵥ m + 1)) ^ 2)) := lintegral_mono fun w => mul_le_mul_right (h1 w) _
      _ = _ := by
          simp only [mul_add (M.bel h _), mul_left_comm _ (ENNReal.ofReal (1 / 4))]
          rw [lintegral_add_right _ ((bq _ _).const_mul _), lintegral_const_mul _ (bq _ _), M.square hY, ← ENNReal.ofReal_mul q4, lacks]
          congr 3; ring
  exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h2

lemma lacks_up (R : Bends B top g κ) (hY : 0 < Y) (h u) : lacks B M top h u ≤ ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) u + κ * sure g (M.C h)⁻¹) := by
  obtain ⟨x, hx⟩ := R.high (M.mean h)
  have h3 := M.squares hY h (f := fun w => top w - B.pay w u) (x - B.keys u) g (a := top (M.mean h) - B.pay (M.mean h) u) (r := κ * (1 / 2)) (sub_nonneg.2 (R.up _ _)) (by have := R.hκ; linarith) (fun w => sub_nonneg.2 (R.up _ _)) fun w => by
    have h1 := hx w
    simp only [Body.pay, sub_dotProduct, dotProduct_sub] at h1 ⊢
    linarith
  refine h3.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  rw [PricedEpisodes.doubt, nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit)]; ring

lemma asks_under {Z T T' : Matrix k k ℝ} (hZ : ∃ (z : ι → k → ℝ) (c : ℝ), 0 ≤ c ∧ Z = c • ∑ l, vecMulVec (z l) (z l)) (h : Under T T') : (Z * T).trace ≤ (Z * T').trace := by
  obtain ⟨z, c, hc, rfl⟩ := hZ
  simp only [smul_mul_assoc, trace_smul, Finset.sum_mul, trace_sum, trace_form, smul_eq_mul]
  exact mul_le_mul_of_nonneg_left (sum_le_sum fun l _ => h _) hc

/-- What an agent pays at an episode, by the test: `ν` times its loss, and what it doesn't know. -/
noncomputable def owes (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (ν : ℝ) (σ : ℕ → H → U) (m : ℕ) (w : k → ℝ) (h : H) : ℝ≥0∞ := ENNReal.ofReal (ν * (top w - B.pay w (σ m h)) + sure g (M.C h)⁻¹)

/-- **A test, in one world.** `Z m` asks after what is known when `m` episodes are left; `a m`: what that is worth. If no way tells beside the best place more than it loses (`hp`), what any agent pays there is no less than the test says, with the best place's own telling given to it for nothing. -/
lemma tested (R : Bends B top g κ) (D : Beside B Y F Δ) (hY : 0 < Y) (hν : 0 ≤ ν) (w : k → ℝ) {a : ℕ → ℝ} {Z : ℕ → Matrix k k ℝ} (hZ : ∀ m, ∃ (z : ι → k → ℝ) (c : ℝ), 0 ≤ c ∧ Z m = c • ∑ l, vecMulVec (z l) (z l))
    (ha : ∀ m P, P.PosDef → a m ≤ sure g P + (Z m * P).trace) (hp : ∀ n < N, ∀ u o, 2 * ∑ m ∈ range n, (Z m * Δ w u o).trace ≤ ν * (top w - B.pay w u)) (n) (hn : n ≤ N) : ∀ h,
    ENNReal.ofReal (∑ m ∈ range n, (a m - (Z m * ((M.C h)⁻¹ + (2 * (n - 1 - m : ℕ) : ℝ) • F w)).trace)) ≤ count B M (owes B M top g ν σ) σ n w h := by
  induction n with
  | zero => intro h; simp
  | succ n ih =>
    intro h
    set u := σ n h with hu
    set r := ∑ m ∈ range (n + 1), (a m - (Z m * ((M.C h)⁻¹ + (2 * (n + 1 - 1 - m : ℕ) : ℝ) • F w)).trace) with hr
    have P0 := (M.pos h).inv
    have l0 : 0 ≤ ν * (top w - B.pay w u) + sure g (M.C h)⁻¹ := add_nonneg (mul_nonneg hν (sub_nonneg.2 (R.up _ _))) (sure_nn h)
    have h1 : ∀ o, ENNReal.ofReal r ≤ owes B M top g ν σ n w h + B.tell M (count B M (owes B M top g ν σ) σ n) u o L w h := fun o => by
      have h2 : ∀ h', Goes B M u o L h h' → r ≤ (ν * (top w - B.pay w u) + sure g (M.C h)⁻¹) + ∑ m ∈ range n, (a m - (Z m * ((M.C h')⁻¹ + (2 * (n - 1 - m : ℕ) : ℝ) • F w)).trace) := fun h' hh => by
        have h3 := ha n _ P0
        have h4 := hp n (by omega) u o
        rw [hr, sum_range_succ, goes_told B M hY u o L h h' hh]
        have h5 : ∀ m ∈ range n, a m - (Z m * ((M.C h)⁻¹ + (2 * (n + 1 - 1 - m : ℕ) : ℝ) • F w)).trace ≤ a m - (Z m * ((M.C h)⁻¹ + B.told Y L u o + (2 * (n - 1 - m : ℕ) : ℝ) • F w)).trace + 2 * (Z m * Δ w u o).trace := fun m hm => by
          have h6 := asks_under (hZ m) (D.more w u o)
          have e : ((n + 1 - 1 - m : ℕ) : ℝ) = (n - 1 - m : ℕ) + 1 := by have := mem_range.1 hm; exact_mod_cast (by omega : n + 1 - 1 - m = n - 1 - m + 1)
          rw [e]
          simp only [mul_add, trace_add, mul_smul_comm, trace_smul, smul_eq_mul] at h6 ⊢
          linarith
        have h7 := sum_le_sum h5
        rw [sum_add_distrib, ← mul_sum] at h7
        have h8 : ((n + 1 - 1 - n : ℕ) : ℝ) = 0 := by simp
        rw [h8, mul_zero, zero_smul, add_zero]
        linarith
      rw [owes, ← hu, ← tell_same B M hY u o (ENNReal.ofReal r) L w h, add_comm, ← B.tell_add M hY (fun _ => ENNReal.ofReal _)]
      refine tell_goes B M u o L w h fun h' hh => ?_
      rw [add_comm]
      exact (ENNReal.ofReal_le_ofReal (h2 h' hh)).trans (ENNReal.ofReal_add_le.trans (add_le_add le_rfl (ih (by omega) h')))
    calc ENNReal.ofReal r = ∑ o, ENNReal.ofReal (B.p u o) * ENNReal.ofReal r := by rw [← sum_mul, chances, one_mul]
      _ ≤ ∑ o, ENNReal.ofReal (B.p u o) * (owes B M top g ν σ n w h + B.tell M (count B M (owes B M top g ν σ) σ n) u o L w h) := sum_le_sum fun o _ => mul_le_mul_right (h1 o) _
      _ = _ := by simp only [mul_add, sum_add_distrib, ← sum_mul, chances, one_mul]; rfl

lemma owes_meas (R : Bends B top g κ) (hσ : ∀ n, Measurable (σ n)) (n) : Measurable fun p : (k → ℝ) × H => owes B M top g ν σ n p.1 p.2 := by
  have m1 : Measurable fun p : (k → ℝ) × H => σ n p.2 := (hσ n).comp measurable_snd
  exact ((((R.mtop.comp measurable_fst).sub ((meas_dot (B.keys_meas.comp m1) measurable_fst).sub (B.mfare.comp m1))).const_mul _).add (doubt_meas.comp measurable_snd)).ennreal_ofReal

lemma loss_meas (R : Bends B top g κ) (hσ : ∀ n, Measurable (σ n)) (n) : Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (top p.1 - B.pay p.1 (σ n p.2)) := by
  have m1 : Measurable fun p : (k → ℝ) × H => σ n p.2 := (hσ n).comp measurable_snd
  exact ((R.mtop.comp measurable_fst).sub ((meas_dot (B.keys_meas.comp m1) measurable_fst).sub (B.mfare.comp m1))).ennreal_ofReal

lemma loss_at (R : Bends B top g κ) (u) : Measurable fun w : k → ℝ => ENNReal.ofReal (top w - B.pay w u) :=
  (R.mtop.sub ((meas_dot measurable_const measurable_id).sub_const _)).ennreal_ofReal

lemma owes_once (R : Bends B top g κ) (hY : 0 < Y) (hν : 0 ≤ ν) (n h) : ∫⁻ w, M.bel h w * owes B M top g ν σ n w h ≤ ENNReal.ofReal (1 + ν) * lacks B M top h (σ n h) := by
  have m0 := loss_at (B := B) R (σ n h)
  have m3 : Measurable fun w => M.bel h w * ENNReal.ofReal (top w - B.pay w (σ n h)) := (M.bel_meas h).mul m0
  have h1 : ∀ w, M.bel h w * owes B M top g ν σ n w h = ENNReal.ofReal ν * (M.bel h w * ENNReal.ofReal (top w - B.pay w (σ n h))) + M.bel h w * ENNReal.ofReal (sure g (M.C h)⁻¹) := fun w => by
    rw [owes, ENNReal.ofReal_add (mul_nonneg hν (sub_nonneg.2 (R.up _ _))) (sure_nn h), ENNReal.ofReal_mul hν]; ring
  have h2 : ENNReal.ofReal (sure g (M.C h)⁻¹) ≤ lacks B M top h (σ n h) := (ENNReal.ofReal_le_ofReal (by linarith [sub_nonneg.2 (R.up (M.mean h) (σ n h))])).trans (lacks_ge R hY h (σ n h))
  calc _ = ENNReal.ofReal ν * lacks B M top h (σ n h) + ENNReal.ofReal (sure g (M.C h)⁻¹) := by
        simp only [h1]
        rw [lintegral_add_left (m3.const_mul _), lintegral_const_mul _ m3, lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul, lacks]
    _ ≤ ENNReal.ofReal ν * lacks B M top h (σ n h) + lacks B M top h (σ n h) := add_le_add le_rfl h2
    _ = _ := by rw [add_comm 1 ν, ENNReal.ofReal_add hν zero_le_one, ENNReal.ofReal_one, add_mul, one_mul]

lemma owes_all (R : Bends B top g κ) (hY : 0 < Y) (hν : 0 ≤ ν) (hσ : ∀ n, Measurable (σ n)) (n h) : ∫⁻ w, M.bel h w * count B M (owes B M top g ν σ) σ n w h ≤ ENNReal.ofReal (1 + ν) * ∫⁻ w, M.bel h w * B.lose M top σ n w h := by
  have mh : ∀ h : H, Measurable fun w : k → ℝ => (w, h) := fun h => measurable_id.prodMk measurable_const
  have ml := loss_meas (B := B) R hσ
  have m2 : Measurable fun w => M.bel h w * B.lose M top σ n w h := (M.bel_meas h).mul ((B.lose_meas M R.mtop hσ n).comp (mh h))
  have h1 := count_le B M hY (f := owes B M top g ν σ) (g := fun m w h => ENNReal.ofReal (1 + ν) * ENNReal.ofReal (top w - B.pay w (σ m h))) (owes_meas R hσ) (fun n => (ml n).const_mul _) hσ (fun n h => by
    have m3 : Measurable fun w => M.bel h w * ENNReal.ofReal (top w - B.pay w (σ n h)) := (M.bel_meas h).mul (loss_at R (σ n h))
    refine (owes_once R hY hν n h).trans (le_of_eq ?_)
    rw [lacks, ← lintegral_const_mul _ m3]
    exact lintegral_congr fun w => mul_left_comm _ _ _) n h
  refine h1.trans (le_of_eq ?_)
  rw [count_mul B M ml hσ, ← lose_count, ← lintegral_const_mul _ m2]
  exact lintegral_congr fun w => mul_left_comm _ _ _

/-- **What no agent gets below, by any test**, in any body whose best pay bends at least by `Σ g gᵀ`, from any belief. The test may be made for each world. -/
theorem by_test (R : Bends B top g κ) (D : Beside B Y F Δ) (hY : 0 < Y) (hν : 0 ≤ ν) (hσ : ∀ n, Measurable (σ n)) {a : (k → ℝ) → ℕ → ℝ} {Z : (k → ℝ) → ℕ → Matrix k k ℝ} (hZ : ∀ w m, ∃ (z : ι → k → ℝ) (c : ℝ), 0 ≤ c ∧ Z w m = c • ∑ l, vecMulVec (z l) (z l))
    (ha : ∀ w m P, P.PosDef → a w m ≤ sure g P + (Z w m * P).trace) (hp : ∀ w, ∀ n < N, ∀ u o, 2 * ∑ m ∈ range n, (Z w m * Δ w u o).trace ≤ ν * (top w - B.pay w u)) (h) :
    ∫⁻ w, M.bel h w * ENNReal.ofReal (∑ m ∈ range N, (a w m - (Z w m * ((M.C h)⁻¹ + (2 * (N - 1 - m : ℕ) : ℝ) • F w)).trace)) ≤ ENNReal.ofReal (1 + ν) * ∫⁻ w, M.bel h w * B.lose M top σ N w h :=
  (lintegral_mono fun w => mul_le_mul_right (tested R D hY hν w (hZ w) (ha w) (hp w) N le_rfl h) _).trans (owes_all R hY hν hσ N h)

/-- **Its own price is paid**: in every life from `h`, for every episode: whatever could have been told in it beside the best place, by the falls that its telling would have met later IN THAT LIFE, is worth no more than `λ` times what it would have lost. -/
def Paid (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (Δ : (k → ℝ) → U → O → Matrix k k ℝ) (lam : ℝ) (σ : ℕ → H → U) (N : ℕ) (h : H) : Prop :=
  ∀ r, Life B M σ N h r → ∀ n < N, ∀ w u o, ∑ m ∈ range n, (fall g (M.C (r m))⁻¹ * Δ w u o).trace ≤ lam * (top w - B.pay w u)

lemma fall_shape (A : Matrix k k ℝ) : ∃ (z : ι → k → ℝ) (c : ℝ), 0 ≤ c ∧ fall g A = c • ∑ l, vecMulVec (z l) (z l) := ⟨fun l => A⁻¹ *ᵥ g l, 1 / 2, by norm_num, rfl⟩

lemma fall_self {A : Matrix k k ℝ} (hA : A.PosDef) : (fall g A * A).trace = sure g A := by
  rw [fall_asks, PricedEpisodes.doubt]
  refine congrArg _ (Finset.sum_congr rfl fun l _ => ?_)
  have := inv_form_eq hA (g l); linarith

/-- The best place's own telling, along a life: its own acts told it too, but for what they lay beside. -/
lemma own_life (D : Beside B Y F Δ) (hY : 0 < Y) (w : k → ℝ) (n) : ∀ (h : H) (r : ℕ → H), Life B M σ n h r → (∀ j < n, ∀ o, ∑ m ∈ range j, (fall g (M.C (r m))⁻¹ * Δ w (σ j (r j)) o).trace ≤ lam * (top w - B.pay w (σ j (r j)))) →
    ∑ m ∈ range n, (fall g (M.C (r m))⁻¹ * ((4 : ℝ) • (M.C h)⁻¹ + (2 * (n - 1 - m : ℕ) : ℝ) • F w)).trace ≤ 4 * ∑ m ∈ range n, sure g (M.C (r m))⁻¹ + 4 * lam * ∑ j ∈ range n, (top w - B.pay w (σ j (r j))) := by
  induction n with
  | zero => intro h r _ _; simp
  | succ n ih =>
    rintro h r ⟨rfl, o, h', _, hg, hl⟩ hp
    have h1 := ih h' r hl fun j hj => hp j (by omega)
    have h2 := hp n (by omega) o
    rw [goes_told B M hY _ o L _ h' hg] at h1
    rw [sum_range_succ, sum_range_succ, sum_range_succ]
    have h5 : ∀ m ∈ range n, (fall g (M.C (r m))⁻¹ * ((4 : ℝ) • (M.C (r n))⁻¹ + (2 * (n + 1 - 1 - m : ℕ) : ℝ) • F w)).trace ≤
        (fall g (M.C (r m))⁻¹ * ((4 : ℝ) • ((M.C (r n))⁻¹ + B.told Y L (σ n (r n)) o) + (2 * (n - 1 - m : ℕ) : ℝ) • F w)).trace + 4 * (fall g (M.C (r m))⁻¹ * Δ w (σ n (r n)) o).trace := fun m hm => by
      have h6 := asks_under (fall_shape (g := g) (M.C (r m))⁻¹) (D.less w (σ n (r n)) o)
      have e : ((n + 1 - 1 - m : ℕ) : ℝ) = (n - 1 - m : ℕ) + 1 := by have := mem_range.1 hm; exact_mod_cast (by omega : n + 1 - 1 - m = n - 1 - m + 1)
      rw [e]
      simp only [mul_add, smul_add, trace_add, mul_smul_comm, trace_smul, smul_eq_mul] at h6 ⊢
      linarith
    have h7 := sum_le_sum h5
    rw [sum_add_distrib, ← mul_sum] at h7
    have h8 : ((n + 1 - 1 - n : ℕ) : ℝ) = 0 := by simp
    rw [h8, mul_zero, zero_smul, add_zero, mul_smul_comm, trace_smul, smul_eq_mul, fall_self (M.pos (r n)).inv]
    linarith

lemma scaled_line {A P : Matrix k k ℝ} (hP : P.PosDef) (s : ℝ) : 2 * s * sure g A ≤ sure g P + (s ^ 2 • fall g A * P).trace := by
  rw [smul_mul_assoc, trace_smul, smul_eq_mul, fall_asks, PricedEpisodes.doubt, PricedEpisodes.doubt]
  have h : ∀ l, 2 * s * (g l ⬝ᵥ A⁻¹ *ᵥ g l) - s ^ 2 * ((A⁻¹ *ᵥ g l) ⬝ᵥ P *ᵥ (A⁻¹ *ᵥ g l)) ≤ g l ⬝ᵥ P⁻¹ *ᵥ g l := fun l => by
    have h1 := inv_form_ge hP (g l) (s • (A⁻¹ *ᵥ g l))
    simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul] at h1
    refine le_trans (le_of_eq (by ring)) h1
  have h2 := sum_le_sum fun l (_ : l ∈ univ) => h l
  rw [sum_sub_distrib, ← mul_sum, ← mul_sum] at h2
  linarith

/-- What an agent doesn't know, over a life. -/
noncomputable def unknown (B : Body k U O L) (M : Mind k H Y) (g : ι → k → ℝ) (σ : ℕ → H → U) (N : ℕ) (h : H) : ℝ≥0∞ := ∫⁻ w, M.bel h w * count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) σ N w h

/-- What an agent gives away by its own mean, over a life: all its asking. -/
noncomputable def given (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (σ : ℕ → H → U) (N : ℕ) (h : H) : ℝ≥0∞ := ∫⁻ w, M.bel h w * count B M (fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (σ m h))) σ N w h

/-- What an agent that pays its own price doesn't know, against ANY agent `σ'`. -/
lemma unknown_le (R : Bends B top g κ) (D : Beside B Y F Δ) (hY : 0 < Y) (hl : 0 ≤ lam) (hs1 : 0 ≤ 2 * s - 4 * s ^ 2) (hσ : ∀ n, Measurable (σ n)) (hσ' : ∀ n, Measurable (σ' n)) {h} (hp : Paid B M top g Δ lam σ N h) :
    ENNReal.ofReal (2 * s - 4 * s ^ 2) * unknown B M g σ N h ≤ ENNReal.ofReal (1 + 2 * lam * s ^ 2) * (∫⁻ w, M.bel h w * B.lose M top σ' N w h) + ENNReal.ofReal (4 * lam * s ^ 2) * ∫⁻ w, M.bel h w * B.lose M top σ N w h := by
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have b := M.bel_meas h
  have ml := loss_meas (B := B) R hσ
  have mc : ∀ _ : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (sure g (M.C p.2)⁻¹) := fun _ => (doubt_meas.comp measurable_snd).ennreal_ofReal
  have h1 : ∀ w, ENNReal.ofReal (2 * s - 4 * s ^ 2) * count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) σ N w h ≤ count B M (owes B M top g (2 * lam * s ^ 2) σ') σ' N w h + ENNReal.ofReal (4 * lam * s ^ 2) * B.lose M top σ N w h := fun w => by
    have h2 := count_lives B M (σ := σ) (f := fun _ _ h => ENNReal.ofReal (2 * s - 4 * s ^ 2) * ENNReal.ofReal (sure g (M.C h)⁻¹)) (g := fun m w h => ENNReal.ofReal (4 * lam * s ^ 2) * ENNReal.ofReal (top w - B.pay w (σ m h))) hY w (count B M (owes B M top g (2 * lam * s ^ 2) σ') σ' N w h) N 0 0 h fun r hr => by
      have ht := tested (M := M) (σ := σ') (a := fun m => 2 * s * sure g (M.C (r m))⁻¹) (Z := fun m => s ^ 2 • fall g (M.C (r m))⁻¹) R D hY (by positivity : 0 ≤ 2 * lam * s ^ 2) w (fun m => ⟨fun l => ((M.C (r m))⁻¹)⁻¹ *ᵥ g l, s ^ 2 * (1 / 2), by positivity, by rw [fall, smul_smul]⟩)
        (fun m P hP => scaled_line hP s) (N := N) (fun n hn u o => by
          have := mul_le_mul_of_nonneg_left (hp r hr n hn w u o) (by positivity : 0 ≤ 2 * s ^ 2)
          simp only [smul_mul_assoc, trace_smul, smul_eq_mul, ← mul_sum]; linarith) N le_rfl h
      have ho := own_life D hY w N h r hr fun j hj o => hp r hr j hj w _ o
      have l0 : ∀ j, 0 ≤ top w - B.pay w (σ j (r j)) := fun j => sub_nonneg.2 (R.up _ _)
      have p0 : ∀ m, 0 ≤ (fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace := fun m => by
        rw [fall_asks]; exact mul_nonneg (by norm_num) (sum_nonneg fun l _ => form_nonneg (M.pos h).inv _)
      rw [zero_add, add_zero, ← mul_sum, ← mul_sum, ← ENNReal.ofReal_sum_of_nonneg fun m _ => sure_nn (r m), ← ENNReal.ofReal_sum_of_nonneg fun m _ => l0 m, ← ENNReal.ofReal_mul hs1, ← ENNReal.ofReal_mul (by positivity)]
      refine (ENNReal.ofReal_le_ofReal ?_).trans (ENNReal.ofReal_add_le.trans (add_le_add ht le_rfl))
      have e : ∑ m ∈ range N, (2 * s * sure g (M.C (r m))⁻¹ - (s ^ 2 • fall g (M.C (r m))⁻¹ * ((M.C h)⁻¹ + (2 * (N - 1 - m : ℕ) : ℝ) • F w)).trace) =
          2 * s * ∑ m ∈ range N, sure g (M.C (r m))⁻¹ - s ^ 2 * (∑ m ∈ range N, (fall g (M.C (r m))⁻¹ * ((4 : ℝ) • (M.C h)⁻¹ + (2 * (N - 1 - m : ℕ) : ℝ) • F w)).trace - 3 * ∑ m ∈ range N, (fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace) := by
        rw [mul_sum, mul_sum, ← sum_sub_distrib, mul_sum, ← sum_sub_distrib]
        refine Finset.sum_congr rfl fun m _ => ?_
        simp only [smul_mul_assoc, mul_add, trace_add, mul_smul_comm, trace_smul, smul_eq_mul]; ring
      have h3 : 0 ≤ ∑ m ∈ range N, (fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace := sum_nonneg fun m _ => p0 m
      have h4 := mul_le_mul_of_nonneg_left ho (sq_nonneg s)
      have h5 := mul_nonneg (sq_nonneg s) h3
      rw [e]; nlinarith
    rw [zero_add, add_zero, count_mul B M mc hσ, count_mul B M ml hσ, ← lose_count] at h2
    exact h2
  have m1 : Measurable fun w => M.bel h w * count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) σ N w h := b.mul ((count_meas B M mc hσ N).comp mh)
  have m2 : Measurable fun w => M.bel h w * B.lose M top σ N w h := b.mul ((B.lose_meas M R.mtop hσ N).comp mh)
  rw [unknown, ← lintegral_const_mul _ m1]
  refine le_trans ?_ (add_le_add (owes_all R hY (by positivity) hσ' N h) le_rfl)
  rw [← lintegral_const_mul _ m2, ← lintegral_add_right _ (m2.const_mul _)]
  refine lintegral_mono fun w => ?_
  rw [mul_left_comm, mul_left_comm (ENNReal.ofReal (4 * lam * s ^ 2)), ← mul_add]
  exact mul_le_mul_right (h1 w) _

/-- An agent's loss: what it gives away by its mean, and what it doesn't know. -/
lemma lose_split (R : Bends B top g κ) (hY : 0 < Y) (hσ : ∀ n, Measurable (σ n)) (h) : ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ given B M top σ N h + ENNReal.ofReal κ * unknown B M g σ N h := by
  have mh : ∀ h : H, Measurable fun w : k → ℝ => (w, h) := fun h => measurable_id.prodMk measurable_const
  have mc : ∀ _ : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (sure g (M.C p.2)⁻¹) := fun _ => (doubt_meas.comp measurable_snd).ennreal_ofReal
  have mg : ∀ m : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (top (M.mean p.2) - B.pay (M.mean p.2) (σ m p.2)) := fun m =>
    ((R.mtop.comp M.mmean).sub ((meas_dot (B.keys_meas.comp (hσ m)) M.mmean).sub (B.mfare.comp (hσ m)))).ennreal_ofReal.comp measurable_snd
  have mk : ∀ _ : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal κ * ENNReal.ofReal (sure g (M.C p.2)⁻¹) := fun m => (mc m).const_mul _
  rw [lose_count]
  refine (count_le B M hY (g := fun m w h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (σ m h)) + ENNReal.ofReal κ * ENNReal.ofReal (sure g (M.C h)⁻¹)) (loss_meas R hσ) (fun m => (mg m).add (mk m)) hσ (fun n h => ?_) N h).trans (le_of_eq ?_)
  · rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul, ← ENNReal.ofReal_mul (zero_le_one.trans R.hκ), ← ENNReal.ofReal_add (sub_nonneg.2 (R.up _ _)) (mul_nonneg (zero_le_one.trans R.hκ) (sure_nn h))]
    exact lacks_up R hY h (σ n h)
  · have m1 : Measurable fun w => M.bel h w * count B M (fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (σ m h))) σ N w h := (M.bel_meas h).mul ((count_meas B M mg hσ N).comp (mh h))
    have m2 : Measurable fun w => M.bel h w * count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) σ N w h := (M.bel_meas h).mul ((count_meas B M mc hσ N).comp (mh h))
    rw [count_add B M mg hσ, count_mul B M mc hσ, given, unknown, ← lintegral_const_mul _ m2, ← lintegral_add_left m1]
    refine lintegral_congr fun w => ?_
    ring

lemma unknown_fin (M : Mind k H Y) (hY : 0 < Y) (n) : ∀ h : H, unknown B M g σ n h ≤ n * ENNReal.ofReal (sure g (M.C h)⁻¹) := by
  have key : ∀ (n : ℕ) (w : k → ℝ) (h : H), count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) σ n w h ≤ (n : ℝ≥0∞) * ENNReal.ofReal (sure g (M.C h)⁻¹) := fun n => by
    induction n with
    | zero => intro w h; simp [count]
    | succ n ih =>
      intro w h
      have h1 : ∀ o, B.tell M (count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) σ n) (σ n h) o L w h ≤ n * ENNReal.ofReal (sure g (M.C h)⁻¹) := fun o => by
        rw [← tell_same B M hY (σ n h) o (n * ENNReal.ofReal (sure g (M.C h)⁻¹)) L w h]
        refine tell_goes B M _ o L w h fun h' hh => (ih w h').trans (mul_le_mul_right (ENNReal.ofReal_le_ofReal (doubt_mono (M.pos h).inv (M.pos h').inv fun y => ?_)) _)
        have := (told_psd (Y := Y) B L (σ n h) o).dotProduct_mulVec_nonneg y
        rw [star_trivial] at this
        rw [goes_told B M hY _ o L h h' hh, add_mulVec, dotProduct_add]; linarith
      calc _ ≤ ENNReal.ofReal (sure g (M.C h)⁻¹) + ∑ o, ENNReal.ofReal (B.p (σ n h) o) * (n * ENNReal.ofReal (sure g (M.C h)⁻¹)) := add_le_add le_rfl (sum_le_sum fun o _ => mul_le_mul_right (h1 o) _)
        _ = _ := by rw [← sum_mul, chances]; push_cast; ring
  intro h
  refine (lintegral_mono fun w => mul_le_mul_right (key n w h) _).trans (le_of_eq ?_)
  rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]

/-- The arithmetic of it. -/
lemma settle {V V' G S : ℝ≥0∞} (hκ1 : 1 ≤ κ) (hl : 0 ≤ lam) (Sf : S ≠ ⊤) (h2 : V ≤ G + ENNReal.ofReal κ * S)
    (h : ∀ s, 0 ≤ s → 0 ≤ 2 * s - 4 * s ^ 2 → ENNReal.ofReal (2 * s - 4 * s ^ 2) * S ≤ ENNReal.ofReal (1 + 2 * lam * s ^ 2) * V' + ENNReal.ofReal (4 * lam * s ^ 2) * V) : V ≤ ENNReal.ofReal (5 * κ * (1 + lam * κ)) * V' + 2 * G := by
  have hκ : 0 < κ := by linarith
  set s := 1 / (4 + 4 * lam * κ) with hs
  have s0 : 0 < s := by positivity
  have s1 : s * (4 + 4 * lam * κ) = 1 := by rw [hs]; field_simp
  have lk : 0 ≤ lam * κ := by positivity
  have s2 : s ≤ 1 / 4 := by nlinarith [mul_nonneg s0.le lk]
  have h1 := h s s0.le (by nlinarith)
  have h3 : ENNReal.ofReal (2 * s - 4 * s ^ 2) * S ≤ ENNReal.ofReal (1 + 2 * lam * s ^ 2) * V' + ENNReal.ofReal (4 * lam * s ^ 2) * G + ENNReal.ofReal (4 * lam * s ^ 2 * κ) * S := by
    refine h1.trans ?_
    rw [add_assoc]
    refine add_le_add le_rfl ((mul_le_mul_right h2 _).trans (le_of_eq ?_))
    rw [ENNReal.ofReal_mul (by positivity : 0 ≤ 4 * lam * s ^ 2)]; ring
  have h4 : ENNReal.ofReal s * S ≤ ENNReal.ofReal (1 + 2 * lam * s ^ 2) * V' + ENNReal.ofReal (4 * lam * s ^ 2) * G := by
    have e : 2 * s - 4 * s ^ 2 = s + 4 * lam * s ^ 2 * κ := by linear_combination -s * s1
    rw [e, ENNReal.ofReal_add s0.le (by positivity), add_mul] at h3
    exact (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top ENNReal.ofReal_ne_top Sf)).1 h3
  have h5 : ENNReal.ofReal κ * S ≤ ENNReal.ofReal (5 * κ * (1 + lam * κ)) * V' + G := by
    have e : ENNReal.ofReal κ * S = ENNReal.ofReal (κ / s) * (ENNReal.ofReal s * S) := by rw [← mul_assoc, ← ENNReal.ofReal_mul (by positivity)]; congr 2; field_simp
    rw [e]
    refine (mul_le_mul_right h4 _).trans ?_
    rw [mul_add, ← mul_assoc, ← mul_assoc, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)]
    have e1 : 1 / s = 4 + 4 * lam * κ := by rw [hs, one_div_one_div]
    have e2 : κ / s * (4 * lam * s ^ 2) = 4 * (lam * κ) * s := by field_simp
    have e3 : κ / s * (1 + 2 * lam * s ^ 2) = κ * (4 + 4 * lam * κ) + 2 * (lam * κ) * s := by rw [← e1]; field_simp
    refine add_le_add (mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _) ?_
    · rw [e3]
      have : 2 * (lam * κ) * s ≤ 1 / 2 := by nlinarith
      nlinarith
    · refine (mul_le_mul_left (ENNReal.ofReal_le_ofReal (by rw [e2]; nlinarith : _ ≤ (1 : ℝ))) _).trans ?_
      rw [ENNReal.ofReal_one, one_mul]
  refine h2.trans ((add_le_add le_rfl h5).trans (le_of_eq ?_)); ring

lemma unknown_ne (M : Mind k H Y) (hY : 0 < Y) (n) (h : H) : unknown B M g σ n h ≠ ⊤ := ((unknown_fin M hY n h).trans_lt (ENNReal.mul_lt_top (by simp) ENNReal.ofReal_lt_top)).ne

/-- **Near the best there is.** Any body, any number of episodes, any belief at the start, ANY agent `σ'`: an agent that has its own price paid loses at most `5 κ (1 + λ κ)` times what `σ'` does, and twice what it gives away by its own mean. -/
theorem near_bayes (R : Bends B top g κ) (D : Beside B Y F Δ) (hY : 0 < Y) (hl : 0 ≤ lam) (hσ : ∀ n, Measurable (σ n)) (hσ' : ∀ n, Measurable (σ' n)) {h} (hp : Paid B M top g Δ lam σ N h) :
    ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ ENNReal.ofReal (5 * κ * (1 + lam * κ)) * (∫⁻ w, M.bel h w * B.lose M top σ' N w h) + 2 * given B M top σ N h :=
  settle R.hκ hl (unknown_ne M hY N h) (lose_split R hY hσ h) fun _ _ hs1 => unknown_le R D hY hl hs1 hσ hσ' hp

/-- **And with nothing beside it, if its asking pays**: if what it gives away is no more than `b` times what it doesn't know, it is within `5 (κ + b) (1 + λ (κ + b))` of any agent. -/
theorem near_bayes_paying (R : Bends B top g κ) (D : Beside B Y F Δ) (hY : 0 < Y) (hl : 0 ≤ lam) {b : ℝ} (hb : 0 ≤ b) (hσ : ∀ n, Measurable (σ n)) (hσ' : ∀ n, Measurable (σ' n)) {h} (hp : Paid B M top g Δ lam σ N h)
    (hg : given B M top σ N h ≤ ENNReal.ofReal b * unknown B M g σ N h) :
    ∫⁻ w, M.bel h w * B.lose M top σ N w h ≤ ENNReal.ofReal (5 * (κ + b) * (1 + lam * (κ + b))) * (∫⁻ w, M.bel h w * B.lose M top σ' N w h) := by
  have h1 := settle (G := 0) (κ := κ + b) (by linarith [R.hκ]) hl (unknown_ne (B := B) (g := g) (σ := σ) M hY N h) (V := ∫⁻ w, M.bel h w * B.lose M top σ N w h) (V' := ∫⁻ w, M.bel h w * B.lose M top σ' N w h) (by
    rw [zero_add, add_comm κ b, ENNReal.ofReal_add hb (zero_le_one.trans R.hκ), add_mul]
    exact (lose_split R hY hσ h).trans (add_le_add hg le_rfl)) fun _ _ hs1 => unknown_le R D hY hl hs1 hσ hσ' hp
  simpa using h1

/-- What the falls of a life ask for all it was told, is no more than all it didn't know. -/
lemma asked_back (hY : 0 < Y) (n) : ∀ (h : H) (r : ℕ → H), Life B M σ n h r → ∀ c : ℕ → ℝ, (∀ j < n, ∀ o, c j ≤ ∑ m ∈ range j, (fall g (M.C (r m))⁻¹ * B.told Y L (σ j (r j)) o).trace) →
    ∑ j ∈ range n, c j ≤ ∑ m ∈ range n, (sure g (M.C (r m))⁻¹ - (fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace) := by
  induction n with
  | zero => intro h r _ c _; simp
  | succ n ih =>
    rintro h r ⟨rfl, o, h', _, hg, hl⟩ c hc
    have h1 := ih h' r hl c fun j hj => hc j (by omega)
    have h2 := hc n (by omega) o
    rw [goes_told B M hY _ o L _ h' hg] at h1
    simp only [mul_add, trace_add, ← sub_sub] at h1
    rw [sum_sub_distrib] at h1
    rw [sum_range_succ, sum_range_succ, fall_self (M.pos (r n)).inv]
    linarith

/-- Its asking pays if each way it lives costs no more, by its mean, than `b` times what it tells is worth by the falls that it then meets. -/
theorem asking_pays (R : Bends B top g κ) (hY : 0 < Y) {b : ℝ} (hb : 0 ≤ b) (hσ : ∀ n, Measurable (σ n)) {h}
    (hg : ∀ r, Life B M σ N h r → ∀ j < N, ∀ o, top (M.mean (r j)) - B.pay (M.mean (r j)) (σ j (r j)) ≤ b * ∑ m ∈ range j, (fall g (M.C (r m))⁻¹ * B.told Y L (σ j (r j)) o).trace) :
    given B M top σ N h ≤ ENNReal.ofReal b * unknown B M g σ N h := by
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have mc : ∀ _ : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (sure g (M.C p.2)⁻¹) := fun _ => (doubt_meas.comp measurable_snd).ennreal_ofReal
  have m1 : Measurable fun w => M.bel h w * count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) σ N w h := (M.bel_meas h).mul ((count_meas B M mc hσ N).comp mh)
  rw [given, unknown, ← lintegral_const_mul _ m1]
  have : Nonempty O := by
    by_contra hO
    have : IsEmpty O := not_nonempty_iff.1 hO
    simpa using B.one (σ 0 h)
  obtain ⟨o⟩ := this
  refine lintegral_mono fun w => ?_
  rw [mul_left_comm]
  refine mul_le_mul_right ?_ _
  have h1 := count_lives B M (σ := σ) (f := fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (σ m h))) (g := fun _ _ h => ENNReal.ofReal b * ENNReal.ofReal (sure g (M.C h)⁻¹)) hY w 0 N 0 0 h fun r hr => by
    rw [zero_add, zero_add, zero_add, ← mul_sum, ← ENNReal.ofReal_sum_of_nonneg fun m _ => sure_nn (r m), ← ENNReal.ofReal_sum_of_nonneg fun m _ => sub_nonneg.2 (R.up _ _), ← ENNReal.ofReal_mul hb]
    refine ENNReal.ofReal_le_ofReal ?_
    rcases hb.eq_or_lt with rfl | hb
    · rw [zero_mul]; exact sum_nonpos fun j hj => by simpa using hg r hr j (mem_range.1 hj) o
    have h2 := asked_back (g := g) hY N h r hr (fun j => (top (M.mean (r j)) - B.pay (M.mean (r j)) (σ j (r j))) / b) fun j hj o => by rw [div_le_iff₀' hb]; exact hg r hr j hj o
    rw [← sum_div, div_le_iff₀' hb] at h2
    refine h2.trans (mul_le_mul_of_nonneg_left (sum_le_sum fun m _ => sub_le_self _ ?_) hb.le)
    rw [fall_asks]; exact mul_nonneg (by norm_num) (sum_nonneg fun l _ => form_nonneg (M.pos h).inv _)
  rw [zero_add, zero_add, zero_add, count_mul B M mc hσ] at h1
  exact h1
end Near

/-! ### Why no single `b` serves: the best place tells more the farther out it lies -/

section Never
variable {k ι U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}

/-- **No body has both.** If the best pay bends everywhere at least by `Σ g gᵀ`, and what the best way tells stays under one `T₀` at every mean, then `g = 0`: there was nothing to learn. So a factor between the least and the most a way about the mean tells, whatever the mean, is never finite. -/
theorem never_both {B : Body k U O L} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} (hY : 0 < Y) (up : ∀ v u, B.pay v u ≤ top v) (low : ∀ m, ∃ x, ∀ v, top m + x ⬝ᵥ (v - m) + 1 / 2 * ∑ l, (g l ⬝ᵥ (v - m)) ^ 2 ≤ top v)
    {T₀ : Matrix k k ℝ} (best : ∀ v, ∃ u, B.pay v u = top v ∧ Under (∑ o, B.p u o • B.told Y L u o) T₀) (l : ι) : g l = 0 := by
  obtain ⟨x, hx⟩ := low 0
  set e := g l ⬝ᵥ g l with he
  set c := L * Y ^ 2 * (g l ⬝ᵥ T₀ *ᵥ g l) with hc
  have key : ∀ t : ℝ, 0 < t → t * (e ^ 2 / 2) ≤ |x ⬝ᵥ g l| + (c + 1) := fun t ht => by
    obtain ⟨u, h1, h2⟩ := best (t • g l)
    have h3 := hx (t • g l)
    have h4 := up 0 u
    have h5 : (B.keys u ⬝ᵥ g l) ^ 2 ≤ c := by
      have a1 : B.keys u ⬝ᵥ g l = ∑ o, B.p u o * ∑ i ∈ range L, B.key i u o ⬝ᵥ g l := by simp only [Body.keys, sum_dotProduct, smul_dotProduct, smul_eq_mul]
      have a2 := h2 (g l)
      simp only [sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul, smul_eq_mul, Body.told, form_vec, ← mul_sum] at a2
      have a3 : (∑ o, B.p u o * ∑ i ∈ range L, B.key i u o ⬝ᵥ g l) ^ 2 ≤ ∑ o, B.p u o * (∑ i ∈ range L, B.key i u o ⬝ᵥ g l) ^ 2 := by
        set z := fun o => ∑ i ∈ range L, B.key i u o ⬝ᵥ g l
        set μ := ∑ o, B.p u o * z o with hμ
        have h1 : 0 ≤ ∑ o, B.p u o * (z o - μ) ^ 2 := sum_nonneg fun o _ => mul_nonneg (B.nn u o) (sq_nonneg _)
        have h2 : ∑ o, B.p u o * (z o - μ) ^ 2 = ∑ o, B.p u o * z o ^ 2 - 2 * μ * ∑ o, B.p u o * z o + μ ^ 2 * ∑ o, B.p u o := by
          rw [Finset.mul_sum (a := 2 * μ), Finset.mul_sum (a := μ ^ 2), ← sum_sub_distrib, ← sum_add_distrib]; exact Finset.sum_congr rfl fun o _ => by ring
        rw [h2, B.one, ← hμ] at h1; nlinarith
      have a4 : ∀ o, (∑ i ∈ range L, B.key i u o ⬝ᵥ g l) ^ 2 ≤ L * ∑ i ∈ range L, (B.key i u o ⬝ᵥ g l) ^ 2 := fun o => by
        have := sum_mul_sq_le_sq_mul_sq (range L) (fun _ => (1 : ℝ)) fun i => B.key i u o ⬝ᵥ g l
        simpa using this
      rw [a1]
      refine a3.trans ((sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (a4 o) (B.nn u o)).trans ?_)
      calc _ = L * Y ^ 2 * ∑ o, B.p u o * ((Y ^ 2)⁻¹ * ∑ i ∈ range L, (B.key i u o ⬝ᵥ g l) ^ 2) := by
            rw [mul_sum]; exact Finset.sum_congr rfl fun o _ => by field_simp
        _ ≤ c := mul_le_mul_of_nonneg_left a2 (by positivity)
    have h6 : B.keys u ⬝ᵥ g l ≤ c + 1 := by nlinarith [sq_nonneg (B.keys u ⬝ᵥ g l - 1)]
    have h7 : (g l ⬝ᵥ (t • g l)) ^ 2 ≤ ∑ i, (g i ⬝ᵥ (t • g l)) ^ 2 := single_le_sum (f := fun i => (g i ⬝ᵥ (t • g l)) ^ 2) (fun _ _ => sq_nonneg _) (mem_univ l)
    simp only [Body.pay, dotProduct_smul, dotProduct_zero, smul_eq_mul, sub_zero, ← he] at h1 h3 h4 h7
    have h8 := neg_abs_le (x ⬝ᵥ g l)
    have h9 : t * (t * (e ^ 2 / 2)) ≤ t * (|x ⬝ᵥ g l| + (c + 1)) := by nlinarith
    exact le_of_mul_le_mul_left h9 ht
  have e0 : e ^ 2 = 0 := by
    by_contra h0
    have p : 0 < e ^ 2 := lt_of_le_of_ne (sq_nonneg _) (Ne.symm h0)
    have a0 := abs_nonneg (x ⬝ᵥ g l)
    set b := |x ⬝ᵥ g l| + (c + 1) with hb
    have h1 := key ((|b| + 1) * 2 / e ^ 2) (by positivity)
    have h2 : (|b| + 1) * 2 / e ^ 2 * (e ^ 2 / 2) = |b| + 1 := by rw [div_mul_div_cancel₀ p.ne']; ring
    rw [h2] at h1; linarith [le_abs_self b]
  exact dotProduct_self_eq_zero.1 (pow_eq_zero_iff (two_ne_zero) |>.1 e0)
end Never

/-! ### A body with places and moves -/

section Chain
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y ρ p : ℝ} {S N : ℕ}

lemma self_nonneg' (y : k → ℝ) : 0 ≤ y ⬝ᵥ y := sum_nonneg fun _ _ => mul_self_nonneg _

/-- Where the moves `u` have led at the act `l`. -/
def place (u : Fin S → k → ℝ) (l : ℕ) : k → ℝ := ∑ s : Fin S, if (s : ℕ) ≤ l then u s else 0

lemma place_meas (l : ℕ) : Measurable fun u : Fin S → k → ℝ => place u l :=
  Finset.measurable_sum _ fun s _ => by split_ifs <;> fun_prop

/-- **A chain.** An episode begins at nought and has `S` acts. Each is a move `u s`, any at all, that costs `ρ |u s|² / 2`; and each place on the way is paid by where it is, `x · v`, and chance. -/
noncomputable def chain (S : ℕ) (ρ : ℝ) : Body k (Fin S → k → ℝ) Unit S where
  p _ _ := 1
  key l u _ := place u l
  fare u := ρ / 2 * ∑ s, u s ⬝ᵥ u s
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey l _ := place_meas l
  mfare := (Finset.measurable_sum _ fun s _ => meas_dot (measurable_pi_apply s) (measurable_pi_apply s)).const_mul _

/-- The acts that a move serves. -/
def left (s : Fin S) : ℝ := S - (s : ℕ)

/-- How much there is to win in a chain. -/
noncomputable def reach (S : ℕ) (ρ : ℝ) : ℝ := (∑ s : Fin S, left s ^ 2) / ρ

noncomputable def crown (S : ℕ) (ρ : ℝ) (v : k → ℝ) : ℝ := reach S ρ / 2 * (v ⬝ᵥ v)

/-- The best moves for `v`. -/
noncomputable def go (ρ : ℝ) (v : k → ℝ) (s : Fin S) : k → ℝ := (left s / ρ) • v

lemma chain_keys (u) : (chain S ρ : Body k _ _ S).keys u = ∑ s, left s • u s := by
  simp only [Body.keys, univ_unique, sum_singleton, chain, one_smul, place]
  rw [sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [← sum_filter, sum_const, ← Nat.cast_smul_eq_nsmul ℝ]
  congr 1
  have : (range S).filter (fun l => (s : ℕ) ≤ l) = Ico (s : ℕ) S := by ext l; simp [and_comm]
  rw [this, Nat.card_Ico, left, Nat.cast_sub s.2.le]

lemma chain_loss (hρ : 0 < ρ) (v : k → ℝ) (u) : crown S ρ v - (chain S ρ).pay v u = ρ / 2 * ∑ s, (u s - go ρ v s) ⬝ᵥ (u s - go ρ v s) := by
  rw [Body.pay, chain_keys, crown, reach]
  simp only [chain, go, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, sum_dotProduct, mul_sum, sum_mul, sum_div, ← sum_sub_distrib]
  rw [← sub_eq_zero, ← sum_sub_distrib]
  refine Finset.sum_eq_zero fun s _ => ?_
  rw [dotProduct_comm v (u s)]; field_simp; ring

/-- The bend of `crown`. -/
noncomputable def rays (S : ℕ) (ρ : ℝ) (l : k) : k → ℝ := Pi.single l √(reach S ρ)

lemma reach_nonneg (hρ : 0 < ρ) : 0 ≤ reach S ρ := div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) hρ.le

lemma rays_sq (hρ : 0 < ρ) (y : k → ℝ) : ∑ l, (rays S ρ l ⬝ᵥ y) ^ 2 = reach S ρ * (y ⬝ᵥ y) := by
  simp only [rays, single_dotProduct, mul_pow, Real.sq_sqrt (reach_nonneg hρ), ← mul_sum]
  simp only [dotProduct, ← sq]

lemma pay_le (hρ : 0 < ρ) (v : k → ℝ) (u) : (chain S ρ).pay v u ≤ crown S ρ v := by
  have : 0 ≤ crown S ρ v - (chain S ρ).pay v u := by rw [chain_loss hρ]; exact mul_nonneg (by positivity) (sum_nonneg fun s _ => self_nonneg' _)
  linarith

lemma chain_bends (hρ : 0 < ρ) : Bends (chain S ρ) (crown S ρ : (k → ℝ) → ℝ) (rays S ρ) 1 := by
  have e : ∀ m v : k → ℝ, crown S ρ v = crown S ρ m + (reach S ρ • m) ⬝ᵥ (v - m) + 1 / 2 * ∑ l, (rays S ρ l ⬝ᵥ (v - m)) ^ 2 := fun m v => by
    rw [rays_sq hρ]
    simp only [crown, dotProduct_sub, sub_dotProduct, smul_dotProduct, smul_eq_mul, dotProduct_comm v m]; ring
  exact ⟨le_rfl, (meas_dot measurable_id measurable_id).const_mul _, pay_le hρ, fun m => ⟨_, fun v => (e m v).ge⟩, fun m => ⟨_, fun v => by rw [one_mul]; exact (e m v).le⟩⟩

lemma place_sub (u u' : Fin S → k → ℝ) (l) : place u l - place u' l = place (u - u') l := by
  simp only [place, ← sum_sub_distrib]; exact Finset.sum_congr rfl fun s _ => by split_ifs <;> simp

/-- Places lie no farther out than the moves can lead. -/
lemma places_le (u : Fin S → k → ℝ) : ∑ l ∈ range S, place u l ⬝ᵥ place u l ≤ S ^ 2 * ∑ s, u s ⬝ᵥ u s := by
  have h1 : ∀ l, place u l ⬝ᵥ place u l ≤ S * ∑ s, u s ⬝ᵥ u s := fun l => by
    have e : ∀ j, place u l j = ∑ s : Fin S, if (s : ℕ) ≤ l then u s j else 0 := fun j => by
      rw [place, Finset.sum_apply]; exact Finset.sum_congr rfl fun s _ => by split_ifs <;> rfl
    simp only [dotProduct]
    rw [sum_comm, mul_sum]
    refine sum_le_sum fun j _ => ?_
    have h2 := sum_mul_sq_le_sq_mul_sq univ (fun _ : Fin S => (1 : ℝ)) fun s => if (s : ℕ) ≤ l then u s j else 0
    simp only [one_mul, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at h2
    rw [e, ← sq]
    refine h2.trans (mul_le_mul_of_nonneg_left (sum_le_sum fun s _ => ?_) (by positivity))
    split_ifs <;> nlinarith [mul_self_nonneg (u s j)]
  refine (sum_le_card_nsmul _ _ _ fun l _ => h1 l).trans (le_of_eq ?_)
  rw [card_range, nsmul_eq_mul]; ring

lemma chain_beside : Beside (chain S ρ : Body k _ _ S) Y (fun w => (chain S ρ).told Y S (go ρ w) ()) (fun w u o => apart (chain S ρ) Y (go ρ w) u o) := beside_best _ () (fun _ => rfl) _

/-- What a test asks of what lies beside the best places. -/
lemma asks_beside (z : k → k → ℝ) (c : ℝ) (w : k → ℝ) (u o) {t : ℝ} (hc : 0 ≤ c) (ht : ∀ y : k → ℝ, ∑ j, (y ⬝ᵥ z j) ^ 2 ≤ t * (y ⬝ᵥ y)) :
    ((c • ∑ j, vecMulVec (z j) (z j)) * apart (chain S ρ) Y (go ρ w) u o).trace ≤ c * t * S ^ 2 / Y ^ 2 * ∑ s, (u s - go ρ w s) ⬝ᵥ (u s - go ρ w s) := by
  simp only [smul_mul_assoc, trace_smul, Finset.sum_mul, trace_sum, trace_form, smul_eq_mul, apart, form_sum, chain, place_sub]
  rw [← mul_sum, sum_comm]
  have h1 := sum_le_sum fun l (_ : l ∈ range S) => ht (place (u - go ρ w) l)
  rw [← mul_sum] at h1
  rcases isEmpty_or_nonempty k with hk | ⟨⟨j⟩⟩
  · simp
  have t0 : 0 ≤ t := by
    have := (sum_nonneg fun j _ => sq_nonneg _ : 0 ≤ ∑ i, ((Pi.single j 1 : k → ℝ) ⬝ᵥ z i) ^ 2).trans (ht (Pi.single j 1)); simpa using this
  have h2 := h1.trans (mul_le_mul_of_nonneg_left (places_le (u - go ρ w)) t0)
  have h3 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ c * (Y ^ 2)⁻¹)
  refine le_trans (le_of_eq (by ring)) (h3.trans (le_of_eq ?_))
  simp only [Pi.sub_apply]; field_simp

lemma spread_out {A : Matrix k k ℝ} (hA : A.PosDef) {a : ℝ} (ha : 0 < a) (h : ∀ y : k → ℝ, a * (y ⬝ᵥ y) ≤ y ⬝ᵥ A *ᵥ y) (hρ : 0 < ρ) (y : k → ℝ) : ∑ j, (y ⬝ᵥ A⁻¹ *ᵥ rays S ρ j) ^ 2 ≤ reach S ρ / a ^ 2 * (y ⬝ᵥ y) := by
  have e : ∀ j, y ⬝ᵥ A⁻¹ *ᵥ rays S ρ j = rays S ρ j ⬝ᵥ A⁻¹ *ᵥ y := fun j => form_swap hA.inv.isHermitian _ _
  simp only [e, rays_sq hρ]
  set x := A⁻¹ *ᵥ y with hx
  have h1 := h x
  rw [hx, (undo hA y).1, ← hx] at h1
  have h2 : 0 ≤ (a • x - y) ⬝ᵥ (a • x - y) := self_nonneg' _
  simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm y x] at h2
  have h3 : a ^ 2 * (x ⬝ᵥ x) ≤ y ⬝ᵥ y := by nlinarith
  rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
  nlinarith [mul_le_mul_of_nonneg_left h3 (reach_nonneg (S := S) hρ)]

/-- **When a chain's own price is paid**: where after the first episode every direction is known `a` at least, whatever comes, `λ = N θ S² / (ρ a² Y²)`. -/
theorem chain_paid (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) {a : ℝ} (ha : 0 < a) {σ : ℕ → H → Fin S → k → ℝ} {h} (hk : ∀ r, Life (chain S ρ) M σ N h r → ∀ m, m + 1 < N → ∀ y : k → ℝ, a * (y ⬝ᵥ y) ≤ y ⬝ᵥ (M.C (r m))⁻¹ *ᵥ y) :
    Paid (chain S ρ) M (crown S ρ) (rays S ρ) (fun w u o => apart (chain S ρ) Y (go ρ w) u o) (N * reach S ρ * S ^ 2 / (ρ * a ^ 2 * Y ^ 2)) σ N h := fun r hr n hn w u o => by
  have h1 : ∀ m ∈ range n, (fall (rays S ρ) (M.C (r m))⁻¹ * apart (chain S ρ) Y (go ρ w) u o).trace ≤ 1 / 2 * (reach S ρ / a ^ 2) * S ^ 2 / Y ^ 2 * ∑ s, (u s - go ρ w s) ⬝ᵥ (u s - go ρ w s) := fun m hm =>
    asks_beside _ _ w u o (by norm_num) (spread_out (M.pos (r m)).inv ha (hk r hr m (by have := mem_range.1 hm; omega)) hρ)
  have l0 : 0 ≤ ∑ s, (u s - go ρ w s) ⬝ᵥ (u s - go ρ w s) := sum_nonneg fun s _ => self_nonneg' _
  have t0 := reach_nonneg (S := S) hρ
  refine (sum_le_card_nsmul _ _ _ h1).trans ?_
  rw [card_range, nsmul_eq_mul, chain_loss hρ]
  calc _ ≤ (N : ℝ) * (1 / 2 * (reach S ρ / a ^ 2) * S ^ 2 / Y ^ 2 * ∑ s, (u s - go ρ w s) ⬝ᵥ (u s - go ρ w s)) := mul_le_mul_of_nonneg_right (by exact_mod_cast hn.le) (by positivity)
    _ = _ := by field_simp

variable {σ' : ℕ → H → Fin S → k → ℝ}

lemma chain_more (M : Mind k H Y) (hY : 0 < Y) (σ : ℕ → H → Fin S → k → ℝ) (n) : ∀ (h : H) (r : ℕ → H), Life (chain S ρ) M σ n h r → ∀ m < n, Under (M.C h)⁻¹ (M.C (r m))⁻¹ := by
  induction n with
  | zero => intro h r _ m hm; omega
  | succ n ih =>
    rintro h r ⟨rfl, o, h', _, hg, hl⟩ m hm y
    rcases (Nat.lt_succ_iff.1 hm).eq_or_lt with rfl | hm
    · exact le_rfl
    refine le_trans ?_ (ih h' r hl m hm y)
    have := (told_psd (Y := Y) (chain S ρ) S (σ n (r n)) o).dotProduct_mulVec_nonneg y
    rw [star_trivial] at this
    rw [goes_told _ M hY _ o S _ h' hg, add_mulVec, dotProduct_add]; linarith

lemma go_meas (M : Mind k H Y) : Measurable fun h => (go ρ (M.mean h) : Fin S → k → ℝ) := Measurable.of_eval fun s => M.mmean.const_smul (left s / ρ)

lemma count_none {U O : Type*} [MeasurableSpace U] [Fintype O] {L : ℕ} (B : Body k U O L) (M : Mind k H Y) (hY : 0 < Y) {f : ℕ → (k → ℝ) → H → ℝ≥0∞} {σ : ℕ → H → U} (n) (hf : ∀ m < n, ∀ w h, f m w h = 0) : ∀ w h, count B M f σ n w h = 0 := by
  induction n with
  | zero => exact fun _ _ => rfl
  | succ n ih =>
    intro w h
    have e : count B M f σ n = fun _ _ => 0 := by funext w h; exact ih (fun m hm => hf m (by omega)) w h
    simp only [count, e, tell_same B M hY, hf n (by omega), mul_zero, sum_const_zero, add_zero]

/-- **Living by the mean alone, where enough is known**: `p` in every direction. Any `N`, any mean, any agent beside it. -/
theorem chain_by_mean (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hp : 0 < p) (hσ' : ∀ n, Measurable (σ' n)) {h : H} (h1 : ∀ y : k → ℝ, p * (y ⬝ᵥ y) ≤ y ⬝ᵥ (M.C h)⁻¹ *ᵥ y) :
    ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (fun _ h => go ρ (M.mean h)) N w h ≤ ENNReal.ofReal (5 * (1 + N * reach S ρ * S ^ 2 / (ρ * p ^ 2 * Y ^ 2))) * ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) σ' N w h := by
  have t0 := reach_nonneg (S := S) hρ
  have hp' := chain_paid (S := S) (N := N) M hY hρ hp (σ := fun _ h => go ρ (M.mean h)) (h := h) fun r hr m hm y => (h1 y).trans (chain_more M hY _ N h r hr m (by omega) y)
  have h2 := near_bayes (chain_bends hρ) (chain_beside (Y := Y)) hY (by positivity) (fun _ => go_meas M) hσ' hp'
  have g0 : given (chain S ρ) M (crown S ρ) (fun _ h => go ρ (M.mean h)) N h = 0 := by
    have e := count_none (chain S ρ) M hY (σ := fun _ h => go ρ (M.mean h)) (f := fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (go ρ (M.mean h)))) N fun m _ w h => by rw [chain_loss hρ]; simp
    simp only [given, e, mul_zero, lintegral_zero]
  rw [g0, mul_zero, add_zero, mul_one, mul_one] at h2
  exact h2
end Chain

/-! ### Asked once, and then by the mean -/

section Probe
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y ρ : ℝ} {S N : ℕ}

/-- A step aside: along `j` at one move of every four. -/
noncomputable def stray (S : ℕ) (s : Fin S) : k → ℝ := fun j => if (s : ℕ) = 4 * (Fintype.equivFin k j : ℕ) + 2 then 1 else 0

lemma stray_sum (hS : 4 * Fintype.card k ≤ S) : ∑ s : Fin S, stray S s ⬝ᵥ (stray S s : k → ℝ) = Fintype.card k := by
  simp only [dotProduct]
  rw [sum_comm]
  have : ∀ j : k, ∑ s : Fin S, stray S s j * stray S s j = 1 := fun j => by
    have hj := (Fintype.equivFin k j).2
    rw [sum_eq_single (⟨4 * (Fintype.equivFin k j : ℕ) + 2, by omega⟩ : Fin S)]
    · simp [stray]
    · intro s _ hs
      have : ¬ (s : ℕ) = 4 * (Fintype.equivFin k j : ℕ) + 2 := fun e => hs (Fin.ext e)
      simp [stray, this]
    · simp
  simp [this]

lemma place_step (u : Fin S → k → ℝ) {l : ℕ} (hl : l + 1 < S) : place u (l + 1) = place u l + u ⟨l + 1, hl⟩ := by
  have : u ⟨l + 1, hl⟩ = ∑ s : Fin S, if (s : ℕ) = l + 1 then u s else 0 := by
    rw [sum_eq_single (⟨l + 1, hl⟩ : Fin S)] <;> simp +contextual [Fin.ext_iff]
  rw [this, place, place, ← sum_add_distrib]
  refine Finset.sum_congr rfl fun s _ => ?_
  rcases lt_trichotomy (s : ℕ) (l + 1) with h | h | h
  · simp [show (s : ℕ) ≤ l + 1 by omega, show (s : ℕ) ≤ l by omega, h.ne]
  · simp [h]
  · simp [show ¬ (s : ℕ) ≤ l + 1 by omega, show ¬ (s : ℕ) ≤ l by omega, h.ne']

/-- The steps aside tell in every direction, wherever the best moves lead. -/
lemma stray_tells (hS : 4 * Fintype.card k ≤ S) (E : ℝ) (v y : k → ℝ) : E ^ 2 / 5 * (y ⬝ᵥ y) ≤ ∑ l ∈ range S, (place (go ρ v + E • stray S) l ⬝ᵥ y) ^ 2 := by
  set u : Fin S → k → ℝ := go ρ v + E • stray S with hu
  set x : ℕ → ℝ := fun l => place u l ⬝ᵥ y with hx
  set e : k → ℕ := fun j => (Fintype.equivFin k j : ℕ) with he
  have hj : ∀ j, e j < Fintype.card k := fun j => (Fintype.equivFin k j).2
  -- the third difference of the places of one block
  have h1 : ∀ j, x (4 * e j + 3) - 3 * x (4 * e j + 2) + 3 * x (4 * e j + 1) - x (4 * e j) = -2 * E * y j := fun j => by
    have hj := hj j
    have mv : ∀ l (h : l < S), u ⟨l, h⟩ ⬝ᵥ y = (S - l : ℝ) / ρ * (v ⬝ᵥ y) + E * (stray S ⟨l, h⟩ ⬝ᵥ y) := fun l h => by
      simp only [hu, Pi.add_apply, Pi.smul_apply, go, left, add_dotProduct, smul_dotProduct, smul_eq_mul]
    have s0 : ∀ l (h : l < S), (∀ i, l ≠ 4 * e i + 2) → stray S ⟨l, h⟩ ⬝ᵥ y = 0 := fun l h hn => by
      have : (stray S ⟨l, h⟩ : k → ℝ) = 0 := by funext i; simpa [stray] using hn i
      rw [this, zero_dotProduct]
    have s1 : (stray S ⟨4 * e j + 2, by omega⟩ : k → ℝ) ⬝ᵥ y = y j := by
      have : (stray S ⟨4 * e j + 2, by omega⟩ : k → ℝ) = Pi.single j 1 := by
        funext i
        by_cases hi : i = j
        · subst hi; simp [stray, he]
        · have : e j ≠ e i := fun h => hi ((Fintype.equivFin k).injective (Fin.ext h)).symm
          have : ¬ 4 * e j + 2 = 4 * (Fintype.equivFin k i : ℕ) + 2 := by simp only [he] at this ⊢; omega
          rw [Pi.single_eq_of_ne hi]; exact ite_eq_right this
      rw [this, single_dotProduct, one_mul]
    simp only [hx]
    rw [place_step u (l := 4 * e j + 2) (by omega), place_step u (l := 4 * e j + 1) (by omega), place_step u (l := 4 * e j) (by omega)]
    simp only [add_dotProduct, mv]
    rw [s0 (4 * e j + 2 + 1) _ fun i => by omega, s0 (4 * e j + 1) _ fun i => by omega, show (stray S ⟨4 * e j + 1 + 1, by omega⟩ : k → ℝ) ⬝ᵥ y = y j from s1]
    push_cast; ring
  have h2 : ∀ j, E ^ 2 / 5 * y j ^ 2 ≤ ∑ i ∈ range 4, x (4 * e j + i) ^ 2 := fun j => by
    have := h1 j
    simp only [sum_range_succ, sum_range_zero, zero_add, add_zero]
    set a := x (4 * e j); set b := x (4 * e j + 1); set c := x (4 * e j + 2); set d := x (4 * e j + 3)
    have h3 : (d - 3 * c + 3 * b - a) ^ 2 ≤ 20 * (a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2) := by
      nlinarith [sq_nonneg (3 * d + c), sq_nonneg (3 * d - b), sq_nonneg (d + a), sq_nonneg (c + b), sq_nonneg (c - 3 * a), sq_nonneg (b + 3 * a)]
    rw [this] at h3; nlinarith
  calc _ = ∑ j, E ^ 2 / 5 * y j ^ 2 := by simp only [dotProduct, mul_sum, sq]
    _ ≤ ∑ j, ∑ i ∈ range 4, x (4 * e j + i) ^ 2 := sum_le_sum fun j _ => h2 j
    _ = ∑ l ∈ (univ ×ˢ range 4 : Finset (k × ℕ)).image fun q => 4 * e q.1 + q.2, x l ^ 2 := by
      rw [sum_image, sum_product]
      rintro ⟨i, a⟩ hi ⟨j, b⟩ hj h
      simp only [coe_product, coe_univ, coe_range, Set.mem_prod, Set.mem_univ, Set.mem_Iio, true_and] at hi hj h
      have h3 : e i = e j := by omega
      have h4 : i = j := (Fintype.equivFin k).injective (Fin.ext h3)
      subst h4; simpa using h
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (fun l hl => by
      obtain ⟨⟨j, i⟩, hq, rfl⟩ := mem_image.1 hl
      have := hj j; have := (mem_product.1 hq).2
      simp only [mem_range] at this ⊢; omega) fun _ _ _ => sq_nonneg _

/-- What a life of `N` episodes has to know. -/
noncomputable def enough (S N : ℕ) (Y ρ : ℝ) : ℝ := S * √(N * reach S ρ * ρ) / (Y * ρ)

/-- **An agent in a closed form**: it asks once, in its first episode, and lives by the mean of what it was told from then on. -/
noncomputable def probe (M : Mind k H Y) (ρ : ℝ) (N n : ℕ) (h : H) : Fin S → k → ℝ := go ρ (M.mean h) + (if n + 1 = N then √(5 * Y ^ 2 * enough S N Y ρ) else 0) • stray S

lemma probe_meas (M : Mind k H Y) (n) : Measurable (probe (S := S) M ρ N n) := (go_meas M).add_const _

lemma reach_pos (hρ : 0 < ρ) (hS : 0 < S) : 0 < reach S ρ := by
  refine div_pos (sum_pos (fun s _ => ?_) ⟨⟨0, hS⟩, mem_univ _⟩) hρ
  have h1 : ((s : ℕ) : ℝ) < S := by exact_mod_cast s.2
  have : 0 < left s := sub_pos.2 h1
  positivity

lemma enough_pos (hY : 0 < Y) (hρ : 0 < ρ) (hS : 0 < S) (hN : 0 < N) : 0 < enough S N Y ρ := by
  have := reach_pos hρ hS
  unfold enough; positivity

lemma enough_sq (hY : 0 < Y) (hρ : 0 < ρ) : ρ * enough S N Y ρ ^ 2 * Y ^ 2 = N * reach S ρ * S ^ 2 := by
  have := reach_nonneg (S := S) hρ
  rw [enough, div_pow, mul_pow, Real.sq_sqrt (by positivity)]; field_simp

/-- **From any belief whatever, for any number of episodes**: asking once is within ten times any agent, and a dearth `5 d Y S √(N θ ρ)` beside it. -/
theorem chain_loses (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS0 : 0 < S) (hS : 4 * Fintype.card k ≤ S) (hN : 0 < N) {σ' : ℕ → H → Fin S → k → ℝ} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (probe M ρ N) N w h ≤ ENNReal.ofReal 10 * (∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) σ' N w h) + ENNReal.ofReal (5 * Fintype.card k * Y * S * √(N * reach S ρ * ρ)) := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  have a0 := enough_pos hY hρ hS0 hN
  have a2 := enough_sq (S := S) (N := n + 1) hY hρ
  set a := enough S (n + 1) Y ρ with ha
  set σ : ℕ → H → Fin S → k → ℝ := probe M ρ (n + 1) with hσ
  have s0 : σ n h = go ρ (M.mean h) + √(5 * Y ^ 2 * a) • stray S := by simp [hσ, probe, ha]
  have hE : √(5 * Y ^ 2 * a) ^ 2 = 5 * Y ^ 2 * a := Real.sq_sqrt (by positivity)
  have hp := chain_paid (N := n + 1) M hY hρ a0 (σ := σ) (h := h) fun r hr m hm y => by
    obtain ⟨_, o, h', _, hg, hl⟩ := hr
    refine le_trans ?_ (chain_more M hY σ n h' r hl m (by omega) y)
    rw [goes_told _ M hY _ o S _ h' hg, add_mulVec, dotProduct_add, Body.told, form_sum, s0]
    have h2 := mul_le_mul_of_nonneg_left (stray_tells (ρ := ρ) hS √(5 * Y ^ 2 * a) (M.mean h) y) (by positivity : 0 ≤ (Y ^ 2)⁻¹)
    rw [hE] at h2
    have h3 := form_nonneg (M.pos h).inv y
    have h4 : (Y ^ 2)⁻¹ * (5 * Y ^ 2 * a / 5 * (y ⬝ᵥ y)) = a * (y ⬝ᵥ y) := by field_simp
    rw [h4] at h2
    simp only [chain] at h2 ⊢; linarith
  have h2 := near_bayes (chain_bends hρ) (chain_beside (Y := Y)) hY (by have := reach_nonneg (S := S) hρ; positivity) (fun n => probe_meas M n) hσ' hp
  have l1 : ((n + 1 : ℕ) : ℝ) * reach S ρ * S ^ 2 / (ρ * a ^ 2 * Y ^ 2) = 1 := by rw [← a2]; exact div_self (by positivity)
  have g0 : given (chain S ρ) M (crown S ρ) σ (n + 1) h = ENNReal.ofReal (ρ / 2 * (Fintype.card k * (5 * Y ^ 2 * a))) := by
    have e := count_none (chain S ρ) M hY (σ := σ) (f := fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (σ m h))) n fun m hm w h => by
      rw [chain_loss hρ]; simp [hσ, probe, hm.ne]
    have e' : count (chain S ρ) M (fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (σ m h))) σ n = fun _ _ => 0 := by funext w h; exact e w h
    have e1 : ∀ w, count (chain S ρ) M (fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (σ m h))) σ (n + 1) w h = ENNReal.ofReal (ρ / 2 * (Fintype.card k * (5 * Y ^ 2 * a))) := fun w => by
      rw [count, e']
      simp only [tell_same _ M hY, mul_zero, sum_const_zero, add_zero, chain_loss hρ, s0, Pi.add_apply, add_sub_cancel_left, Pi.smul_apply, smul_dotProduct, dotProduct_smul, smul_eq_mul, ← mul_sum, stray_sum hS]
      rw [← mul_assoc √_, ← sq, hE, mul_comm (5 * Y ^ 2 * a)]
    simp only [given, e1]
    rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one h, one_mul]
  rw [g0, l1] at h2
  refine h2.trans (add_le_add (le_of_eq (by norm_num)) (le_of_eq ?_))
  rw [← ENNReal.ofReal_ofNat 2, ← ENNReal.ofReal_mul (by norm_num), ha, enough]
  congr 1; field_simp
end Probe

/-! ### And no agent does better at wide beliefs -/

section Floor
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y ρ : ℝ} {S N : ℕ}

/-- **What any agent loses**, where along the axes `J` no more than half of `enough` is known: `(|J| − 1) Y √(N θ ρ) / (4 S)` at least. -/
theorem chain_floor (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS : 0 < S) (hN : 0 < N) {σ : ℕ → H → Fin S → k → ℝ} (hσ : ∀ n, Measurable (σ n)) (h : H) (J : Finset k)
    (hk : ∀ y : k → ℝ, (∀ i ∉ J, y i = 0) → y ⬝ᵥ (M.C h)⁻¹ *ᵥ y ≤ enough S N Y ρ / 2 * (y ⬝ᵥ y)) :
    ENNReal.ofReal (((J.card : ℝ) - 1) * Y * √(N * reach S ρ * ρ) / (4 * S)) ≤ ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) σ N w h := by
  have a0 := enough_pos hY hρ hS hN
  have a2 := enough_sq (S := S) (N := N) hY hρ
  have t0 := reach_pos hρ hS
  set a := enough S N Y ρ with ha
  set θ := reach S ρ with hθ
  set z : (k → ℝ) → k → k → ℝ := fun w l => if l ∈ J then (√θ / a) • beside J w l else 0 with hz
  have rs : ∀ (l : k) (y : k → ℝ), rays S ρ l ⬝ᵥ y = √θ * y l := fun l y => by rw [rays, single_dotProduct]
  have sum_in : ∀ f : k → ℝ, ∑ l, (if l ∈ J then f l else 0) = ∑ l ∈ J, f l := fun f => by rw [sum_ite_mem, univ_inter]
  have hs := Real.sq_sqrt t0.le
  -- the test spreads what it asks
  have ht : ∀ w y : k → ℝ, ∑ j, (y ⬝ᵥ z w j) ^ 2 ≤ θ / a ^ 2 * (y ⬝ᵥ y) := fun w y => by
    have e : ∀ j, (y ⬝ᵥ z w j) ^ 2 = if j ∈ J then θ / a ^ 2 * (beside J w j ⬝ᵥ y) ^ 2 else 0 := fun j => by
      simp only [hz]; split_ifs
      · rw [dotProduct_smul, smul_eq_mul, dotProduct_comm, mul_pow, div_pow, hs]
      · simp
    simp only [e]
    rw [sum_in, ← mul_sum]
    refine mul_le_mul_of_nonneg_left ((beside_sum w y).trans ?_) (by positivity)
    simp only [dotProduct, ← sq]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ J) fun _ _ _ => sq_nonneg _
  have h1 := by_test (M := M) (N := N) (a := fun w _ => θ / a * ∑ j ∈ J, beside J w j j) (Z := fun w _ => (1 / 2 : ℝ) • ∑ l, vecMulVec (z w l) (z w l)) (chain_bends hρ) (chain_beside (Y := Y)) hY (by norm_num : (0 : ℝ) ≤ 2) hσ
    (fun w _ => ⟨z w, 1 / 2, by norm_num, rfl⟩) (fun w _ P hP => by
      have h2 : ∀ l, (if l ∈ J then 2 * (θ / a * beside J w l l) else 0) - z w l ⬝ᵥ P *ᵥ z w l ≤ rays S ρ l ⬝ᵥ P⁻¹ *ᵥ rays S ρ l := fun l => by
        refine le_trans (le_of_eq ?_) (inv_form_ge hP (rays S ρ l) (z w l))
        rw [rs]; simp only [hz]; split_ifs
        · rw [Pi.smul_apply, smul_eq_mul]; linear_combination (-2 * beside J w l l / a) * hs
        · simp
      have h3 := sum_le_sum fun l (_ : l ∈ univ) => h2 l
      rw [sum_sub_distrib, sum_in, ← mul_sum, ← mul_sum] at h3
      simp only [smul_mul_assoc, trace_smul, Finset.sum_mul, trace_sum, trace_form, smul_eq_mul, PricedEpisodes.doubt]
      linarith)
    (fun w n hn u o => by
      have h2 := asks_beside (Y := Y) (ρ := ρ) (z w) (1 / 2) w u o (by norm_num) (ht w)
      have l0 : 0 ≤ ∑ s, (u s - go ρ w s) ⬝ᵥ (u s - go ρ w s) := sum_nonneg fun s _ => self_nonneg' _
      rw [sum_const, card_range, nsmul_eq_mul, chain_loss hρ]
      set T := ∑ s, (u s - go ρ w s) ⬝ᵥ (u s - go ρ w s)
      have h3 : (n : ℝ) ≤ N := by exact_mod_cast hn.le
      have h4 : (N : ℝ) * (1 / 2 * (θ / a ^ 2) * S ^ 2 / Y ^ 2 * T) = ρ / 2 * T := by
        field_simp; linear_combination (-T) * a2
      have h5 := mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg n)
      have h6 := mul_le_mul_of_nonneg_right h3 (by positivity : 0 ≤ 1 / 2 * (θ / a ^ 2) * S ^ 2 / Y ^ 2 * T)
      linarith) h
  -- at the best places the test sees nothing; at the start, little
  have h2 : ∀ w : k → ℝ, ((J.card : ℝ) - 1) * Y * √(N * θ * ρ) / S * (3 / 4) ≤ ∑ m ∈ range N, (θ / a * ∑ j ∈ J, beside J w j j - (((1 / 2 : ℝ) • ∑ l, vecMulVec (z w l) (z w l)) * ((M.C h)⁻¹ + (2 * (N - 1 - m : ℕ) : ℝ) • (chain S ρ).told Y S (go ρ w) ())).trace) := fun w => by
    have pl : ∀ l i, place (go (S := S) ρ w) l ⬝ᵥ z w i = 0 := fun l i => by
      simp only [hz]; split_ifs with hi
      · rw [place, sum_dotProduct]
        refine sum_eq_zero fun s _ => ?_
        split_ifs
        · rw [go, smul_dotProduct, dotProduct_smul, dotProduct_comm, beside_self w hi]; simp
        · simp
      · simp
    have f0 : ∀ i, z w i ⬝ᵥ (chain S ρ).told Y S (go ρ w) () *ᵥ z w i = 0 := fun i => by
      rw [Body.told, form_sum]; simp [chain, pl]
    have k1 : ∑ i, z w i ⬝ᵥ (M.C h)⁻¹ *ᵥ z w i ≤ a / 2 * (θ / a ^ 2 * ∑ j ∈ J, beside J w j j) := by
      rw [mul_sum, ← sum_in, mul_sum]
      refine sum_le_sum fun i _ => ?_
      refine (hk (z w i) fun l hl => ?_).trans (mul_le_mul_of_nonneg_left (le_of_eq ?_) (by positivity))
      · simp only [hz]; split_ifs <;> simp [beside, hl]
      · simp only [hz]; split_ifs with hi
        · rw [smul_dotProduct, dotProduct_smul, (beside_norm w hi).1, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq, div_pow, hs]
        · simp
    have k2 : ∀ m ∈ range N, ((J.card : ℝ) - 1) * (θ / a) * (3 / 4) ≤ θ / a * ∑ j ∈ J, beside J w j j - (((1 / 2 : ℝ) • ∑ l, vecMulVec (z w l) (z w l)) * ((M.C h)⁻¹ + (2 * (N - 1 - m : ℕ) : ℝ) • (chain S ρ).told Y S (go ρ w) ())).trace := fun m _ => by
      simp only [smul_mul_assoc, Finset.sum_mul, trace_smul, trace_sum, trace_form, add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, f0, smul_eq_mul, mul_zero, add_zero]
      have b1 := mul_le_mul_of_nonneg_left (beside_trace (J := J) w) (by positivity : 0 ≤ θ / a)
      have b2 : a / 2 * (θ / a ^ 2 * ∑ j ∈ J, beside J w j j) = θ / a * (∑ j ∈ J, beside J w j j) / 2 := by field_simp
      linarith
    have k3 := card_nsmul_le_sum _ _ _ k2
    rw [card_range, nsmul_eq_mul] at k3
    refine le_trans (le_of_eq ?_) k3
    have e : (N : ℝ) * (θ / a) = Y * √(N * θ * ρ) / S := by
      have q2 : √(N * θ * ρ) ^ 2 = N * θ * ρ := Real.sq_sqrt (by positivity)
      have q0 : 0 < √(N * θ * ρ) := by positivity
      rw [ha, enough, ← hθ]; field_simp; linear_combination -q2
    linear_combination (-(3 / 4) * ((J.card : ℝ) - 1)) * e
  have h3 := (lintegral_mono fun w => mul_le_mul_right (ENNReal.ofReal_le_ofReal (h2 w)) (M.bel h w)).trans h1
  rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one h, one_mul] at h3
  have h4 := mul_le_mul_right h3 (ENNReal.ofReal (1 / 3))
  rw [← mul_assoc, ← ENNReal.ofReal_mul (q := 1 + 2) (by norm_num), ← ENNReal.ofReal_mul (by norm_num)] at h4
  rw [show (1 / 3 : ℝ) * (1 + 2) = 1 by norm_num, ENNReal.ofReal_one, one_mul] at h4
  refine le_trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_)) h4
  ring

/-- **So asking once is Bayes-optimal up to a constant of the body alone**, at every belief that knows less than half of `enough` along two axes or more: whatever the noise, the cost of a move, the mean, and the number of episodes. -/
theorem chain_within (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS : 4 * Fintype.card k ≤ S) (hN : 0 < N) {σ' : ℕ → H → Fin S → k → ℝ} (hσ' : ∀ n, Measurable (σ' n)) (h : H) (J : Finset k) (hJ : 2 ≤ J.card)
    (hk : ∀ y : k → ℝ, (∀ i ∉ J, y i = 0) → y ⬝ᵥ (M.C h)⁻¹ *ᵥ y ≤ enough S N Y ρ / 2 * (y ⬝ᵥ y)) :
    ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (probe M ρ N) N w h ≤ ENNReal.ofReal (10 + 40 * (Fintype.card k / J.card) * S ^ 2) * ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) σ' N w h := by
  have hS0 : 0 < S := by have := card_le_univ J; omega
  have hj : (2 : ℝ) ≤ J.card := by exact_mod_cast hJ
  refine (chain_loses M hY hρ hS0 hS hN hσ' h).trans ?_
  rw [ENNReal.ofReal_add (by norm_num) (by positivity), add_mul]
  refine add_le_add le_rfl (le_trans ?_ (mul_le_mul_right (chain_floor M hY hρ hS0 hN hσ' h J hk) _))
  rw [← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have q0 := Real.sqrt_nonneg (N * reach S ρ * ρ)
  set q := √(N * reach S ρ * ρ)
  have e : 40 * (Fintype.card k / J.card) * (S : ℝ) ^ 2 * (((J.card : ℝ) - 1) * Y * q / (4 * S)) = 5 * Fintype.card k * Y * S * q * (2 * ((J.card : ℝ) - 1) / J.card) := by field_simp; ring
  rw [e]
  refine le_mul_of_one_le_right (by positivity) ?_
  rw [one_le_div (by linarith)]; linarith
end Floor

end LeastPlan
end Bamdp

#print axioms Bamdp.LeastPlan.beside_best
#print axioms Bamdp.LeastPlan.by_test
#print axioms Bamdp.LeastPlan.near_bayes
#print axioms Bamdp.LeastPlan.near_bayes_paying
#print axioms Bamdp.LeastPlan.asking_pays
#print axioms Bamdp.LeastPlan.never_both
#print axioms Bamdp.LeastPlan.chain_paid
#print axioms Bamdp.LeastPlan.chain_by_mean
#print axioms Bamdp.LeastPlan.chain_loses
#print axioms Bamdp.LeastPlan.chain_floor
#print axioms Bamdp.LeastPlan.chain_within
