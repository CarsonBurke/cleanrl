import BamdpFrozen
import BamdpWorld
import Mathlib.Analysis.Matrix.Order

/-!
# Planning with a frozen memory on features that a network learns

The rule is that of `BamdpFrozen`: freeze `(P, S)` when an episode starts, act greedily for a value function of the one world `N(Sᵀφ, v)` with the
bonus `κ φᵀPφ / (2 v)`, clip, write the live memory at every step, swap at the end of the episode. Two things are given up here.

The features need not fit. The true mean outcome `μ s a` is any measurable function; the noise is still Gaussian with a known variance `v`.
`W ϑ` is any readout one likes to compare with, for each network `ϑ`. The agent does not know it. `misfit` is the squared distance between `μ s a`
and `W ϑ` applied to the features. No bound over all states and actions is asked for. The misfit is counted on two paths: `own`, at
the steps the agent takes, and `plan`, along the path of one plan `g` in the true world, once per episode. A trainer that replays pays for a third:
the misfit of the new network on every stored step, in `debt`. `best_plan`: some `g` does as well as any policy.

The features may change. Between episodes a trainer `tr` may replace the network and the memory, by any measurable function of the memory, the network
and the notes. `learned_loss` holds for every such trainer. Two trainers are worked out. `carry` keeps `(P, S)` and adds
`ρ` to every variance. `rehearse` keeps the whole life on tape and replays it through the new network.

What is averaged. `own`, `plan`, `taught`, `errs`, `swell`, `jolt`, `slips` and `debts` are means over the agent's own life in the true world,
noise and all. At each episode start of that life `plan` takes a further mean, over the path of `g` in the true world, and one part of `slips` over the
path of `g` in the world the memory predicts. Features chosen from past data are not independent of the noise in that data. Three facts keep the proof whole. The next outcome is fresh:
its noise is independent of the past, which includes the network in use. So a write costs what it did for fixed features, plus its misfit over `v` (`gap_write`).
Under `carry` the old noise is never read again through a new network, except by the choice of the network, and there only the move of its
readout is charged. Under `rehearse` it is read again: the network may have been fitted to the noise its memory is rebuilt from. `replay_errs` pays for
this with four times `log (1 / w ϑ)`, for weights `w` on the networks that are fixed before the life. With `n` candidates that is `4 log n`. With a
countable set of networks it is their description length, which for the raw weights of a large network is far too much.

Results, all for `N` episodes of `H` steps that pay at most `C`, `d` features, `m` outputs, and `J` at least the log det room of the life. What the
critic gets wrong, `slips`, is added to each bound; it is zero for an exact critic, and `exists_sharp` gives one.
* `misfit_rate`: the features stay, the critic is exact. With `D` the squared misfit on both paths, summed over the life, the loss is at most
  `C (3.6 √(N β J) + 2 J + 3.3 √(N D / v))` (`plain`), if `β ≥ 2 (first distance + m J + D / v)`. When `D` grows like `N`, so does this bound.
* `carry_rate`: the same form, if each swap moves the readout by at most `Δ`. `N Δ √t` is added to `J` and to the distance, `t` being the total
  precision, at least `N H L / v` for squared features up to `L`. So it is of use only while the readout moves by less than about `J / √t` in the whole life.
* `replay_rate`: the same form, with the rises of `log det P` at the swaps added to `J`. In `β`, the mean of `debts` per episode takes the place of the
  first distance and of `D / v`.
* `swell_replay`: those rises are at most `N d log (1 + σ + σ²)` if each swap moves the features of the stored life by at most `σ² r0 v`, squared
  and summed. All networks share one prior `P`, and `r0` is its least precision.
* `twins_loss`: neither of the two paths can be left out.
* `fads_loss`: the rises of `log det P` cannot be left out. Features that fit exactly, with one readout for all networks and an exact replay, still
  lose at least `2 / 5` per episode on average, in a bandit with one arm more than there are episodes.

Limits. `W ϑ` is a function of the network alone. For `rehearse` the networks form a countable set. `κ` is tuned to bounds on quantities the agent cannot
see, the misfit among them; `learned_loss_real` holds for any `κ > 0`. A memory carried over through a linear map between old and new features is not
treated. That a steady misfit must cost something in general is known from the literature for linear bandits, and not proved here.
Assumed as in `BamdpFrozen`: `move`, `pay` and `v` are known, actions are finite, pay is never negative, all episodes start in the same state.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Learned

open Bamdp.Frozen Bamdp.Gaussian Bamdp.OneWorld

section General

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]

/-! ### 1. A life in which a trainer may replace the memory between episodes -/

section Walk

/-- The live memory is written at every step. When an episode ends, the trainer `tr` turns it into the memory the next episode starts with. -/
def next (τ : Task S A Y) (M : Memo S A Y Z) (tr : Z → Z) (H : ℕ) (x : Full S Z) (a : A) (y : Y) : Full S Z :=
  let z := M.upd x.2.1 x.1 a y
  if x.2.2.2 ≤ 1 then (τ.move x.1 a y, tr z, tr z, H) else (τ.move x.1 a y, z, x.2.2.1, x.2.2.2 - 1)

/-- State, memory and clock after a history, computed by the writes and the trainer alone. The world does not appear. -/
def after (τ : Task S A Y) (M : Memo S A Y Z) (tr : Z → Z) (H : ℕ) (x0 : Full S Z) : ∀ n, Hist A (ℝ × Y) n → Full S Z
  | 0, _ => x0
  | n + 1, h => next τ M tr H (after τ M tr H x0 n (Fin.init h)) (h (Fin.last n)).1 (h (Fin.last n)).2.2

variable {τ : Task S A Y} {M : Memo S A Y Z} {tr : Z → Z} (htr : Measurable tr) {H : ℕ} {s0 : S} {C : ℝ} {E : Rounds τ H s0 C}

include htr in
lemma next_meas (H : ℕ) : Measurable fun p : (Full S Z × A) × Y => next τ M tr H p.1.1 p.1.2 p.2 := by
  have hs : Measurable fun p : (Full S Z × A) × Y => p.1.1.1 := measurable_fst.fst.fst
  have hz : Measurable fun p : (Full S Z × A) × Y => p.1.1.2.1 := measurable_fst.fst.snd.fst
  have hf : Measurable fun p : (Full S Z × A) × Y => p.1.1.2.2.1 := measurable_fst.fst.snd.snd.fst
  have hc : Measurable fun p : (Full S Z × A) × Y => p.1.1.2.2.2 := measurable_fst.fst.snd.snd.snd
  have ha : Measurable fun p : (Full S Z × A) × Y => p.1.2 := measurable_fst.snd
  have hm : Measurable fun p : (Full S Z × A) × Y => τ.move p.1.1.1 p.1.2 p.2 := τ.move_meas.comp ((hs.prodMk ha).prodMk measurable_snd)
  have hu : Measurable fun p : (Full S Z × A) × Y => M.upd p.1.1.2.1 p.1.1.1 p.1.2 p.2 :=
    M.upd_meas.comp ((hz.prodMk (hs.prodMk ha)).prodMk measurable_snd)
  refine Measurable.ite (hc (measurableSet_Iic (a := 1))) (hm.prodMk ((htr.comp hu).prodMk ((htr.comp hu).prodMk measurable_const)))
    (hm.prodMk (hu.prodMk (hf.prodMk ?_)))
  exact (Measurable.of_discrete (f := fun n : ℕ => n - 1)).comp hc

include htr in
lemma next_meas' (x : Full S Z) (a : A) : Measurable (next τ M tr H x a) :=
  (next_meas htr H).comp (f := fun y => ((x, a), y)) (measurable_const.prodMk measurable_id)

include htr in
lemma after_meas (x0 : Full S Z) : ∀ n, Measurable (after τ M tr H x0 n)
  | 0 => measurable_const
  | n + 1 => by
    have h1 := (after_meas x0 n).comp (measurable_init (A := A) (O := ℝ × Y) (k := n))
    have h2 : Measurable fun h : Hist A (ℝ × Y) (n + 1) => h (Fin.last n) := measurable_pi_apply _
    exact (next_meas htr H).comp ((h1.prodMk h2.fst).prodMk h2.snd.snd)

lemma after_fst (T : Kernel (S × A) Y) [IsMarkovKernel T] (x0 : Full S Z) :
    ∀ n h, (after τ M tr H x0 n h).1 = (real τ T).state x0.1 n h
  | 0, _ => rfl
  | n + 1, h => by
    rw [after, Env.state, ← after_fst T x0 n]
    unfold next; split_ifs <;> rfl

lemma after_snoc (x0 : Full S Z) (n : ℕ) (p : (Hist A (ℝ × Y) n × A) × (ℝ × Y)) :
    after τ M tr H x0 (n + 1) (snoc p) = next τ M tr H (after τ M tr H x0 n p.1.1) p.1.2 p.2.2 := by
  rw [after, init_snoc, snoc_last]

/-- The agent, as a policy: act by the frozen critic of the memory that the history and the trainer leave behind. -/
noncomputable def agent (c : Claims τ M E) (htr : Measurable tr) (x0 : Full S Z) : Policy A (ℝ × Y) :=
  Policy.det (fun n h => c.play (after τ M tr H x0 n h)) fun n => (play_meas c).comp (after_meas htr x0 n)

lemma agent_act (c : Claims τ M E) (htr : Measurable tr) (x0 : Full S Z) (k : ℕ) (h : Hist A (ℝ × Y) k) :
    (agent c htr x0).act k h = Measure.dirac (c.play (after τ M tr H x0 k h)) :=
  Kernel.deterministic_apply ((play_meas c).comp (after_meas (τ := τ) (M := M) (H := H) htr x0 k)) h

/-- Mean of `f`, added up over the `n` steps of life that start in `x`. -/
noncomputable def walk (tr : Z → Z) (c : Claims τ M E) (T : Kernel (S × A) Y) (f : Full S Z → ℝ≥0∞) : ℕ → Full S Z → ℝ≥0∞
  | 0, _ => 0
  | n + 1, x => f x + ∫⁻ y, walk tr c T f n (next τ M tr H x (c.play x) y) ∂(T (x.1, c.play x))

variable (c : Claims τ M E) (T : Kernel (S × A) Y) [IsMarkovKernel T] {f g : Full S Z → ℝ≥0∞}

include htr in
lemma step_meas (hf : Measurable f) : Measurable fun x : Full S Z => ∫⁻ y, f (next τ M tr H x (c.play x) y) ∂(T (x.1, c.play x)) := by
  have hp : Measurable fun q : Full S Z × Y => c.play q.1 := (play_meas c).comp measurable_fst
  exact (hf.comp ((next_meas (τ := τ) (M := M) htr H).comp ((measurable_fst.prodMk hp).prodMk measurable_snd))).lintegral_kernel_prod_right'
    (κ := T.comap (fun x : Full S Z => (x.1, c.play x)) (measurable_fst.prodMk (play_meas c)))

include htr in
lemma walk_meas (hf : Measurable f) : ∀ n, Measurable (walk tr c T f n)
  | 0 => measurable_const
  | n + 1 => hf.add (step_meas htr c T (walk_meas hf n))

include htr in
lemma walk_add (hf : Measurable f) (hg : Measurable g) : ∀ n x, walk tr c T (fun x => f x + g x) n x = walk tr c T f n x + walk tr c T g n x
  | 0, x => by simp [walk]
  | n + 1, x => by
    simp only [walk, walk_add hf hg n]
    have m : Measurable fun y => walk tr c T f n (next τ M tr H x (c.play x) y) := (walk_meas htr c T hf n).comp (next_meas' htr x _)
    rw [lintegral_add_left m]
    ring

include htr in
lemma walk_mul (hf : Measurable f) (r : ℝ≥0∞) : ∀ n x, walk tr c T (fun x => r * f x) n x = r * walk tr c T f n x
  | 0, x => by simp [walk]
  | n + 1, x => by
    simp only [walk, walk_mul hf r n]
    have m : Measurable fun y => walk tr c T f n (next τ M tr H x (c.play x) y) := (walk_meas htr c T hf n).comp (next_meas' htr x _)
    rw [lintegral_const_mul r m, mul_add]

lemma walk_mono (h : ∀ x, f x ≤ g x) : ∀ n x, walk tr c T f n x ≤ walk tr c T g n x
  | 0, _ => le_rfl
  | n + 1, x => add_le_add (h x) (lintegral_mono fun _ => walk_mono h n _)

/-- The mean of a function of the next state, under the law of histories. -/
lemma law_step (x0 : Full S Z) (k : ℕ) {F : Hist A (ℝ × Y) (k + 1) → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ h, F h ∂((real τ T).law x0.1 (agent c htr x0) (k + 1)) =
      ∫⁻ h, ∫⁻ y, F (snoc ((h, c.play (after τ M tr H x0 k h)), (τ.pay (after τ M tr H x0 k h).1 (c.play (after τ M tr H x0 k h)) y, y)))
        ∂(T ((after τ M tr H x0 k h).1, c.play (after τ M tr H x0 k h))) ∂((real τ T).law x0.1 (agent c htr x0) k) := by
  rw [Env.lintegral_law_succ _ _ _ k hF, Env.lintegral_dec _ _ _ k]
  · refine lintegral_congr fun h => ?_
    have m : Measurable fun a => ∫⁻ o, F (snoc ((h, a), o)) ∂((real τ T).obs ((real τ T).sa x0.1 k (h, a))) := by
      have := (hF.comp measurable_snoc).lintegral_kernel_prod_right' (κ := (real τ T).obsAt x0.1 k)
      exact this.comp (f := fun a => (h, a)) (measurable_const.prodMk measurable_id)
    rw [agent_act, lintegral_dirac' _ m]
    have e : (real τ T).sa x0.1 k (h, c.play (after τ M tr H x0 k h)) = ((after τ M tr H x0 k h).1, c.play (after τ M tr H x0 k h)) := by
      rw [Env.sa, after_fst T]
    rw [e]
    exact seen_lintegral τ T _ (F := fun o => F (snoc ((h, c.play (after τ M tr H x0 k h)), o)))
      (hF.comp (measurable_snoc.comp (measurable_const.prodMk measurable_id)))
  · exact (hF.comp measurable_snoc).lintegral_kernel_prod_right' (κ := (real τ T).obsAt x0.1 k)

/-- `walk`, said with the law of histories. -/
lemma walk_split (hf : Measurable f) (x0 : Full S Z) (m : ℕ) : ∀ k, walk tr c T f (m + k) x0 =
    ∑ j ∈ Finset.range k, ∫⁻ h, f (after τ M tr H x0 j h) ∂((real τ T).law x0.1 (agent c htr x0) j)
      + ∫⁻ h, walk tr c T f m (after τ M tr H x0 k h) ∂((real τ T).law x0.1 (agent c htr x0) k) := by
  intro k
  induction k generalizing m with
  | zero => simp [after]
  | succ k ih =>
    have e : m + (k + 1) = m + 1 + k := by ring
    rw [e, ih (m + 1), Finset.sum_range_succ, add_assoc]
    congr 1
    have mw := (walk_meas htr c T hf m).comp (after_meas (τ := τ) (M := M) (H := H) htr x0 (k + 1))
    have := law_step htr c T x0 k (F := fun h => walk tr c T f m (after τ M tr H x0 (k + 1) h)) mw
    rw [this]
    simp only [walk, after_snoc]
    have mf : Measurable fun h => f (after τ M tr H x0 k h) := hf.comp (after_meas htr x0 k)
    rw [lintegral_add_left mf]

lemma walk_eq (hf : Measurable f) (x0 : Full S Z) (n : ℕ) : walk tr c T f n x0 =
    ∑ j ∈ Finset.range n, ∫⁻ h, f (after τ M tr H x0 j h) ∂((real τ T).law x0.1 (agent c htr x0) j) := by
  have := walk_split htr c T hf x0 0 n
  rw [zero_add] at this
  rw [this]; simp [walk]

/-- Mean pay of a step. -/
noncomputable def wage (c : Claims τ M E) (T : Kernel (S × A) Y) (x : Full S Z) : ℝ≥0∞ :=
  ∫⁻ y, ENNReal.ofReal (τ.pay x.1 (c.play x) y) ∂(T (x.1, c.play x))

lemma wage_meas : Measurable (wage c T) := by
  have hp : Measurable fun q : Full S Z × Y => c.play q.1 := (play_meas c).comp measurable_fst
  exact ((τ.pay_meas.comp ((measurable_fst.fst.prodMk hp).prodMk measurable_snd)).ennreal_ofReal).lintegral_kernel_prod_right'
    (κ := T.comap (fun x : Full S Z => (x.1, c.play x)) (measurable_fst.prodMk (play_meas c)))

lemma wage_eq (x : Full S Z) : wage c T x = ENNReal.ofReal (∫ y, τ.pay x.1 (c.play x) y ∂(T (x.1, c.play x))) :=
  (ofReal_integral_eq_lintegral_ofReal (pay_int _ _) (Filter.Eventually.of_forall fun _ => τ.pay_nonneg _ _ _)).symm

/-- What the agent earns is the sum of its mean pay. -/
lemma ret_eq (x0 : Full S Z) (n : ℕ) : 0 ≤ (real τ T).ret x0.1 (agent c htr x0) Prod.fst 1 n ∧
    walk tr c T (wage c T) n x0 = ENNReal.ofReal ((real τ T).ret x0.1 (agent c htr x0) Prod.fst 1 n) := by
  rw [walk_eq htr c T (wage_meas c T)]
  have t0 : 0 ≤ τ.top := top_nonneg τ T (x0.1, c.play x0)
  have hW := flat_envelope (real τ T) (b := τ.top) t0 fun x a => seen_top (T := T) (x, a) le_rfl
  induction n with
  | zero => simp [Env.ret]
  | succ k ih =>
    have h := hW.ret_succ (π := agent c htr x0) (x0 := x0.1) one_pos measurable_fst (k := k) (m := 0) ENNReal.ofReal_ne_top
    simp only [NNReal.coe_one, one_pow, one_mul] at h
    have nn : ∀ p : Hist A (ℝ × Y) k × A, ∫ o, o.1 ∂((real τ T).obs ((real τ T).sa x0.1 k p)) =
        ∫ y, τ.pay ((real τ T).sa x0.1 k p).1 ((real τ T).sa x0.1 k p).2 y ∂(T ((real τ T).sa x0.1 k p)) := fun p =>
      seen_integral τ T _ (F := Prod.fst) measurable_fst
    have n1 : 0 ≤ ∫ p, ∫ o, o.1 ∂((real τ T).obs ((real τ T).sa x0.1 k p)) ∂((real τ T).dec x0.1 (agent c htr x0) k) :=
      integral_nonneg fun p => by dsimp only; rw [nn]; exact integral_nonneg fun y => τ.pay_nonneg _ _ _
    rw [h]
    refine ⟨add_nonneg ih.1 n1, ?_⟩
    rw [Finset.sum_range_succ, ih.2, ENNReal.ofReal_add ih.1 n1]
    congr 1
    have m1 : Measurable fun p : Hist A (ℝ × Y) k × A => ∫ o, o.1 ∂((real τ T).obs ((real τ T).sa x0.1 k p)) :=
      ((measurable_snd.fst.stronglyMeasurable (f := fun q : (Hist A (ℝ × Y) k × A) × (ℝ × Y) => q.2.1)).integral_kernel_prod_right'
        (κ := (real τ T).obsAt x0.1 k)).measurable
    have b1 : ∀ p : Hist A (ℝ × Y) k × A, 0 ≤ ∫ o, o.1 ∂((real τ T).obs ((real τ T).sa x0.1 k p)) ∧
        ∫ o, o.1 ∂((real τ T).obs ((real τ T).sa x0.1 k p)) ≤ τ.top := fun p => by
      rw [nn]; exact mean_mem' (pay_meas' _ _) (fun y => τ.pay_nonneg _ _ _) fun y => τ.pay_le _ _ _
    rw [ofReal_integral_eq_lintegral_ofReal (bdd_int m1 (B := τ.top) fun p => by rw [abs_of_nonneg (b1 p).1]; exact (b1 p).2)
      (Filter.Eventually.of_forall fun p => (b1 p).1), Env.lintegral_dec _ _ _ k m1.ennreal_ofReal]
    refine lintegral_congr fun h => ?_
    have m2 : Measurable fun a => ENNReal.ofReal (∫ o, o.1 ∂((real τ T).obs ((real τ T).sa x0.1 k (h, a)))) :=
      m1.ennreal_ofReal.comp (f := fun a => (h, a)) (measurable_const.prodMk measurable_id)
    rw [agent_act, lintegral_dirac' _ m2, nn, wage_eq]
    rw [Env.sa, ← after_fst T (M := M) (tr := tr) (H := H)]

/-- Everything a life of `n` more steps can still draw on: its pay and the charges `ρ`. -/
noncomputable def life (tr : Z → Z) (c : Claims τ M E) (T : Kernel (S × A) Y) (ρ : Full S Z → ℝ) (n : ℕ) (x : Full S Z) : ℝ≥0∞ :=
  walk tr c T (fun x => ENNReal.ofReal (ρ x) + wage c T x) n x

variable {ρ : Full S Z → ℝ} (hρ : Measurable ρ) (ρ0 : ∀ x, 0 ≤ ρ x)

include htr hρ in
lemma life_meas (n : ℕ) : Measurable (life tr c T ρ n) := walk_meas htr c T (hρ.ennreal_ofReal.add (wage_meas c T)) n

include htr hρ ρ0 in
/-- One step takes from a finite life its pay and its charge. -/
lemma life_step (n : ℕ) (x : Full S Z) (hx : life tr c T ρ (n + 1) x ≠ ∞) :
    (∀ᵐ y ∂(T (x.1, c.play x)), life tr c T ρ n (next τ M tr H x (c.play x) y) ≠ ∞) ∧
    Integrable (fun y => (life tr c T ρ n (next τ M tr H x (c.play x) y)).toReal) (T (x.1, c.play x)) ∧
    (life tr c T ρ (n + 1) x).toReal = ρ x + ∫ y, (τ.pay x.1 (c.play x) y + (life tr c T ρ n (next τ M tr H x (c.play x) y)).toReal)
      ∂(T (x.1, c.play x)) := by
  have m : Measurable fun y => life tr c T ρ n (next τ M tr H x (c.play x) y) := (life_meas htr c T hρ n).comp (next_meas' htr x _)
  have e : life tr c T ρ (n + 1) x = ENNReal.ofReal (ρ x) + wage c T x + ∫⁻ y, life tr c T ρ n (next τ M tr H x (c.play x) y) ∂(T (x.1, c.play x)) := rfl
  have fin : ∫⁻ y, life tr c T ρ n (next τ M tr H x (c.play x) y) ∂(T (x.1, c.play x)) ≠ ∞ := fun h => hx (by rw [e, h, add_top])
  have ae := ae_lt_top m fin
  have i := integrable_toReal_of_lintegral_ne_top m.aemeasurable fin
  refine ⟨ae.mono fun y h => h.ne, i, ?_⟩
  have w := wage_eq c T x
  have p0 : 0 ≤ ∫ y, τ.pay x.1 (c.play x) y ∂(T (x.1, c.play x)) := integral_nonneg fun y => τ.pay_nonneg _ _ _
  rw [e, w, ENNReal.toReal_add (by finiteness) fin, ENNReal.toReal_add (by finiteness) (by finiteness), ENNReal.toReal_ofReal (ρ0 x),
    ENNReal.toReal_ofReal p0, integral_add (pay_int _ _) i, integral_toReal m.aemeasurable ae]
  ring

end Walk

end General

section General

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]

/-! ### 2. The ledger, with a model that may not fit -/

/-- What ties a memory to a world `T` it may be unable to describe. As `Ledger`, with a price `lack` for what no weights can explain, and with no
demand on what happens between episodes. -/
structure Book (M : Memo S A Y Z) (T : Kernel (S × A) Y) (κ k ℓ : ℝ) where
  e : Z → ℝ
  e_pos : ∀ z, 0 < e z
  e_meas : Measurable e
  K : Z → S → A → ℝ
  stand : ∀ z s a, Stand (M.guess (z, (s, a))) (T (s, a)) (K z s a)
  lack : Z → S → A → ℝ
  lack_nonneg : ∀ z s a, 0 ≤ lack z s a
  lack_meas : Measurable fun p : Z × (S × A) => lack p.1 p.2.1 p.2.2
  cost : ∀ z s a, K z s a ≤ e z / κ * M.bonus z s a + lack z s a
  gain : Z → S → A → ℝ
  gain_nonneg : ∀ z s a, 0 ≤ gain z s a
  gain_meas : Measurable fun p : Z × (S × A) => gain p.1 p.2.1 p.2.2
  Older : Z → Z → Prop
  older_refl : ∀ z, Older z z
  older_step : ∀ {z z'} s a y, Older z z' → Older z (M.upd z' s a y)
  spent : Z → Z → ℝ
  spent_self : ∀ z, spent z z = 0
  spent_step : ∀ {z z'} s a y, Older z z' → spent z (M.upd z' s a y) = spent z z' + gain z' s a
  price : ∀ {z z'} s a, Older z z' → spent z z' + gain z' s a < ℓ → M.bonus z s a ≤ k * gain z' s a

variable {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C κ k ℓ : ℝ} {E : Rounds τ H s0 C} {T : Kernel (S × A) Y}

/-- What a step is charged: twice the critic's overclaim, the misfit where the agent stands, what the step teaches, and, if an episode starts, the
memory's error and the shortfall `sh`. -/
noncomputable def charge (c : Claims τ M E) (B : Book M T κ k ℓ) (sh : Z → ℝ) (x : Full S Z) : ℝ :=
  2 * c.over x.2.2.1 (x.2.2.2 - 1) x.1 + 16 * κ / B.e x.2.2.1 * B.lack x.2.2.1 x.1 (c.play x) + (18 * k + C / ℓ) * B.gain x.2.1 x.1 (c.play x)
    + if x.2.2.2 = H then C ^ 2 / (6 * κ) * B.e x.2.1 + sh x.2.1 else 0

section Life

variable [IsMarkovKernel T] (c : Claims τ M E) (B : Book M T κ k ℓ) {sh : Z → ℝ} (sh_meas : Measurable sh) (sh0 : ∀ z, 0 ≤ sh z)
  (hC : 0 < C) (hκ : 0 < κ) (hk : 0 ≤ k) (hℓ : 0 < ℓ) {tr : Z → Z} (htr : Measurable tr)

include sh_meas in
lemma charge_meas : Measurable (charge c B sh) := by
  have h1 : Measurable fun x : Full S Z => c.over x.2.2.1 (x.2.2.2 - 1) x.1 :=
by
    have h := ((err_meas c).sub (c.under_meas.comp measurable_snd.snd.fst)).div_const 2
    have e : (fun x : Full S Z => c.over x.2.2.1 (x.2.2.2 - 1) x.1) = fun x => (c.err - c.under ∘ fun a : Full S Z => a.2.2.1) x / 2 := by
      funext x; simp only [Claims.err, Pi.sub_apply, Function.comp]; ring
    rw [e]; exact h
  have p1 : Measurable fun x : Full S Z => (x.2.2.1, (x.1, c.play x)) := measurable_snd.snd.fst.prodMk (measurable_fst.prodMk (play_meas c))
  have p2 : Measurable fun x : Full S Z => (x.2.1, (x.1, c.play x)) := measurable_snd.fst.prodMk (measurable_fst.prodMk (play_meas c))
  have h2 : Measurable fun x : Full S Z => B.lack x.2.2.1 x.1 (c.play x) := B.lack_meas.comp p1
  have h3 : Measurable fun x : Full S Z => B.gain x.2.1 x.1 (c.play x) := B.gain_meas.comp p2
  have e1 : Measurable fun x : Full S Z => B.e x.2.2.1 := B.e_meas.comp measurable_snd.snd.fst
  have e2 : Measurable fun x : Full S Z => B.e x.2.1 := B.e_meas.comp measurable_snd.fst
  have e3 : Measurable fun x : Full S Z => sh x.2.1 := sh_meas.comp measurable_snd.fst
  have h6 : Measurable fun x : Full S Z => if x.2.2.2 = H then C ^ 2 / (6 * κ) * B.e x.2.1 + sh x.2.1 else 0 :=
    Measurable.ite (measurable_snd.snd.snd (MeasurableSet.singleton H)) ((e2.const_mul _).add e3) measurable_const
  unfold charge
  exact (((h1.const_mul 2).add ((e1.const_div _).mul h2)).add (h3.const_mul _)).add h6

include sh0 hκ in
lemma start_nonneg (x : Full S Z) : 0 ≤ if x.2.2.2 = H then C ^ 2 / (6 * κ) * B.e x.2.1 + sh x.2.1 else 0 := by
  have := (B.e_pos x.2.1).le; have := sh0 x.2.1
  split_ifs <;> positivity

include sh0 hC hκ hk hℓ in
lemma charge_nonneg (x : Full S Z) : 0 ≤ charge c B sh x := by
  have h1 := (over_mem c hC.le x.2.2.1 (x.2.2.2 - 1) x.1).1
  have h2 := B.lack_nonneg x.2.2.1 x.1 (c.play x)
  have h3 := B.gain_nonneg x.2.1 x.1 (c.play x)
  have h4 := start_nonneg (H := H) (C := C) B sh0 hκ x
  have h5 := (B.e_pos x.2.2.1).le
  have h6 : 0 ≤ 16 * κ / B.e x.2.2.1 * B.lack x.2.2.1 x.1 (c.play x) := by positivity
  have h7 : 0 ≤ (18 * k + C / ℓ) * B.gain x.2.1 x.1 (c.play x) := by positivity
  unfold charge; linarith

/-- With `q` whole episodes to come after this one, the rest of life is worth at least `q` times `b`. -/
def Holds (c : Claims τ M E) (B : Book M T κ k ℓ) (tr : Z → Z) (sh : Z → ℝ) (b : ℝ) (q : ℕ) : Prop :=
  ∀ x, Fresh H s0 x → ENNReal.ofReal (q * b) ≤ life tr c T (charge c B sh) (q * H) x

lemma next_last (E : Rounds τ H s0 C) {x : Full S Z} (h : x.2.2.2 = 1) (hs : E.on 1 x.1) (a : A) (y : Y) :
    Fresh H s0 (next τ M tr H x a y) := by
  unfold next; rw [ite_eq_left h.le]; exact ⟨E.reset (E.step a y hs), rfl, rfl⟩

lemma next_more {x : Full S Z} {j : ℕ} (h : x.2.2.2 = j + 2) (a : A) (y : Y) :
    next τ M tr H x a y = (τ.move x.1 a y, M.upd x.2.1 x.1 a y, x.2.2.1, j + 1) := by
  unfold next; rw [ite_eq_right (by omega), h]; rfl

variable {c B} {b : ℝ}

include htr in
/-- Whatever happens in the rest of an episode, the episodes after it are still paid for. -/
lemma life_floor {q : ℕ} (hq : Holds c B tr sh b q) : ∀ j x, x.2.2.2 = j + 1 → E.on (j + 1) x.1 →
    ENNReal.ofReal (charge c B sh x) + ENNReal.ofReal (q * b) ≤ life tr c T (charge c B sh) (q * H + (j + 1)) x := by
  intro j
  have key : ∀ (n : ℕ) (x : Full S Z), (∀ y, ENNReal.ofReal (q * b) ≤ life tr c T (charge c B sh) n (next τ M tr H x (c.play x) y)) →
      ENNReal.ofReal (charge c B sh x) + ENNReal.ofReal (q * b) ≤ life tr c T (charge c B sh) (n + 1) x := fun n x h => by
    refine add_le_add le_self_add ?_
    calc ENNReal.ofReal (q * b) = ∫⁻ _, ENNReal.ofReal (q * b) ∂(T (x.1, c.play x)) := by simp
      _ ≤ _ := lintegral_mono h
  induction j with
  | zero => exact fun x hx hs => key _ x fun y => hq _ (next_last E hx hs _ y)
  | succ j ih =>
    intro x hx hs
    refine key (q * H + (j + 1)) x fun y => le_trans le_add_self (ih _ ?_ ?_)
    · rw [next_more hx]
    · rw [next_more hx]; exact E.step _ y hs

include hC hκ hk hℓ htr sh_meas sh0 in
/-- One step of `claim`: what is known of the next state, for every outcome that leaves a finite bill, gives the claim here. -/
lemma claim_step {q : ℕ} (hq : Holds c B tr sh b q) {z : Z} {η : ℝ} (hη : η = B.e z / (6 * κ)) (hηC : η * C ≤ 1) {j : ℕ} {x : Full S Z}
    {R : ℝ} (hx : x.2.2.2 = j + 1) (hs : E.on (j + 1) x.1) (hz : x.2.2.1 = z) (ho : B.Older z x.2.1) (hR : 0 ≤ R)
    (hRC : R + E.cap (j + 1) x.1 ≤ C) (hfin : life tr c T (charge c B sh) (q * H + (j + 1)) x ≠ ∞)
    (hn : B.spent z x.2.1 + B.gain x.2.1 x.1 (c.play x) < ℓ → ∀ y, life tr c T (charge c B sh) (q * H + j) (next τ M tr H x (c.play x) y) ≠ ∞ →
      bent η C (R + (τ.pay x.1 (c.play x) y + c.V z j (τ.move x.1 (c.play x) y))) + q * b
        ≤ R + τ.pay x.1 (c.play x) y + η * C ^ 2 / 4 + (life tr c T (charge c B sh) (q * H + j) (next τ M tr H x (c.play x) y)).toReal
          + C / ℓ * (B.spent z x.2.1 + B.gain x.2.1 x.1 (c.play x))) :
    bent η C (R + c.V z (j + 1) x.1) + q * b + (if x.2.2.2 = H then C ^ 2 / (6 * κ) * B.e x.2.1 + sh x.2.1 else 0)
      ≤ R + η * C ^ 2 / 4 + (life tr c T (charge c B sh) (q * H + (j + 1)) x).toReal + C / ℓ * B.spent z x.2.1 := by
  have ez := B.e_pos z
  have η0 : 0 < η := by rw [hη]; positivity
  have V0 := c.V_nonneg z (j + 1) x.1
  have V1 := c.V_cap z hs
  have k0 := B.gain_nonneg x.2.1 x.1 (c.play x)
  have o0 := (over_mem c hC.le z j x.1).1
  have x0 := B.lack_nonneg z x.1 (c.play x)
  have p0 : 0 ≤ 16 * κ / B.e z * B.lack z x.1 (c.play x) := by positivity
  have ch : charge c B sh x = 2 * c.over z j x.1 + 16 * κ / B.e z * B.lack z x.1 (c.play x) + (18 * k + C / ℓ) * B.gain x.2.1 x.1 (c.play x)
      + if x.2.2.2 = H then C ^ 2 / (6 * κ) * B.e x.2.1 + sh x.2.1 else 0 := by
    unfold charge; rw [hz, hx]; rfl
  by_cases hg : B.spent z x.2.1 + B.gain x.2.1 x.1 (c.play x) < ℓ
  · have ha : c.play x = c.act z j x.1 := by unfold Claims.play; rw [hz, hx]; rfl
    obtain ⟨fae, iL, eL⟩ := life_step htr c T (charge_meas c B sh_meas) (charge_nonneg c B sh0 hC hκ hk hℓ) (q * H + j) x hfin
    set a := c.play x with hadef
    set P := M.guess (z, (x.1, a))
    let F : Y → ℝ := fun y => R + (τ.pay x.1 a y + c.V z j (τ.move x.1 a y))
    have mg : Measurable fun y => τ.pay x.1 a y + c.V z j (τ.move x.1 a y) := (pay_meas' _ _).add ((V_meas' c z j).comp (move_meas' _ _))
    have mF : Measurable F := mg.const_add R
    have g0 : ∀ y, 0 ≤ τ.pay x.1 a y + c.V z j (τ.move x.1 a y) := fun y => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)
    have F0 : ∀ y, 0 ≤ F y := fun y => add_nonneg hR (g0 y)
    have F1 : ∀ y, F y ≤ C := fun y => by
      have h1 := c.V_cap z (E.step a y hs); have h2 := E.cap_step a y hs
      change R + (τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) ≤ C; linarith
    have ig : Integrable (fun y => τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) P := bdd_int mg (B := C) fun y => by
      rw [abs_of_nonneg (g0 y)]; have := F1 y; change R + (_ + _) ≤ C at this; linarith
    have eF : ∫ y, F y ∂P = R + ∫ y, (τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) ∂P := by
      simp only [F]; rw [integral_add (integrable_const _) ig]; simp
    have ov : c.V z (j + 1) x.1 ≤ ∫ y, (τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) ∂P + M.bonus z x.1 a + c.over z j x.1 := by
      have : c.V z (j + 1) x.1 - target τ M c.V z j x.1 (c.act z j x.1) ≤ c.over z j x.1 := le_max_right _ _
      rw [← ha] at this; unfold target at this; linarith
    have b0 := M.bonus_nonneg z x.1 a
    have m1 := mean_mem' (μ := P) mF F0 F1
    have s1 := bent_mono η0.le hηC (add_nonneg hR V0) (by linarith) m1.1 m1.2 (d := M.bonus z x.1 a + c.over z j x.1) (add_nonneg b0 o0)
      (by rw [eF]; linarith)
    have s2 := bent_swap (B.stand z x.1 a) η0 hηC mF F0 F1
    have ip := pay_int (τ := τ) (T := T) x.1 a
    have iS : Integrable (fun y => τ.pay x.1 a y + (life tr c T (charge c B sh) (q * H + j) (next τ M tr H x a y)).toReal) (T (x.1, a)) := ip.add iL
    have mb : Measurable fun y => bent η C (F y) := mF.add (((mF.sub_const _).pow_const 2).const_mul η)
    have ib : Integrable (fun y => bent η C (F y)) (T (x.1, a)) := bdd_int mb (B := C + η * C ^ 2 / 4) fun y => by
      rw [abs_of_nonneg ((F0 y).trans (le_bent η0.le _))]
      exact (bent_le η0.le (F0 y) (F1 y)).trans (by linarith [F1 y])
    have s3 : ∫ y, bent η C (F y) ∂(T (x.1, a)) ≤
        ∫ y, (τ.pay x.1 a y + (life tr c T (charge c B sh) (q * H + j) (next τ M tr H x a y)).toReal) ∂(T (x.1, a))
        + (R + η * C ^ 2 / 4 + C / ℓ * (B.spent z x.2.1 + B.gain x.2.1 x.1 a) - q * b) := by
      have := integral_mono_ae ib (iS.add (integrable_const (R + η * C ^ 2 / 4 + C / ℓ * (B.spent z x.2.1 + B.gain x.2.1 x.1 a)
        - q * b))) (fae.mono fun y hy => by
          have := hn hg y hy
          change bent η C (R + (τ.pay x.1 a y + c.V z j (τ.move x.1 a y))) ≤ _
          simp only [Pi.add_apply]; linarith)
      refine this.trans (le_of_eq ?_)
      rw [integral_add' iS (integrable_const _)]; simp
    have s5 := B.price x.1 a ho hg
    have s6 : 8 / (3 * η) * B.K z x.1 a ≤ 16 * M.bonus z x.1 a + 16 * κ / B.e z * B.lack z x.1 a := by
      have h1 := mul_le_mul_of_nonneg_left (B.cost z x.1 a) (show 0 ≤ 8 / (3 * η) by positivity)
      refine h1.trans (le_of_eq ?_)
      rw [hη]; field_simp; ring
    have e1 : (q * H + (j + 1)) = q * H + j + 1 := by ring
    rw [e1, eL, ch]
    have e2 : (18 * k + C / ℓ) * B.gain x.2.1 x.1 a = 18 * (k * B.gain x.2.1 x.1 a) + C / ℓ * B.gain x.2.1 x.1 a := by ring
    rw [e2]
    linarith
  · have h1 := bent_le (C := C) η0.le (add_nonneg hR V0) (by linarith)
    have h2 := (ENNReal.toReal_mono hfin (life_floor htr hq j x hx hs))
    have cn := charge_nonneg c B sh0 hC hκ hk hℓ x
    rw [ENNReal.toReal_add (by finiteness) (by finiteness), ENNReal.toReal_ofReal cn] at h2
    have h2' : (q : ℝ) * b ≤ (ENNReal.ofReal (q * b)).toReal := by rw [ENNReal.toReal_ofReal']; exact le_max_left _ _
    have h3 : C ≤ C / ℓ * (B.spent z x.2.1 + B.gain x.2.1 x.1 (c.play x)) := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hℓ]; exact mul_le_mul_of_nonneg_left (not_lt.1 hg) hC.le
    have h4 := c.V_le z (j + 1) x.1
    have h5 := mul_nonneg hk k0
    rw [ch] at h2
    linarith

include hC hκ hk hℓ htr sh_meas sh0 in
/-- **Inside an episode.** What the critic claims is paid out, or drawn from the charges, as long as the frozen memory is not too old. -/
lemma claim {q : ℕ} (hq : Holds c B tr sh b q) {z : Z} {η : ℝ} (hη : η = B.e z / (6 * κ)) (hηC : η * C ≤ 1) : ∀ j x R,
    x.2.2.2 = j + 1 → E.on (j + 1) x.1 → x.2.2.1 = z → B.Older z x.2.1 → 0 ≤ B.spent z x.2.1 →
    0 ≤ R → R + E.cap (j + 1) x.1 ≤ C → life tr c T (charge c B sh) (q * H + (j + 1)) x ≠ ∞ →
    bent η C (R + c.V z (j + 1) x.1) + q * b + (if x.2.2.2 = H then C ^ 2 / (6 * κ) * B.e x.2.1 + sh x.2.1 else 0)
      ≤ R + η * C ^ 2 / 4 + (life tr c T (charge c B sh) (q * H + (j + 1)) x).toReal + C / ℓ * B.spent z x.2.1 := by
  have η0 : 0 < η := by rw [hη]; exact div_pos (B.e_pos z) (by positivity)
  intro j
  induction j with
  | zero =>
    intro x R hx hs hz ho hs0 hR hRC hfin
    refine claim_step sh_meas sh0 hC hκ hk hℓ htr hq hη hηC hx hs hz ho hR hRC hfin fun _ y hy => ?_
    have h1 := (ENNReal.ofReal_le_iff_le_toReal hy).1 (hq _ (next_last (τ := τ) (M := M) E hx hs (c.play x) y))
    have h2 := E.cap_step (c.play x) y hs
    have h3 := E.cap_nonneg 0 (τ.move x.1 (c.play x) y)
    have h4 := τ.pay_nonneg x.1 (c.play x) y
    have h5 := bent_le (C := C) η0.le (add_nonneg hR h4) (by linarith)
    have h6 : 0 ≤ C / ℓ * (B.spent z x.2.1 + B.gain x.2.1 x.1 (c.play x)) :=
      mul_nonneg (by positivity) (add_nonneg hs0 (B.gain_nonneg _ _ _))
    rw [c.V_zero, add_zero]
    simp only [add_zero] at h1 ⊢
    linarith
  | succ j ih =>
    intro x R hx hs hz ho hs0 hR hRC hfin
    refine claim_step sh_meas sh0 hC hκ hk hℓ htr hq hη hηC hx hs hz ho hR hRC hfin fun _ y hy => ?_
    have en := next_more (τ := τ) (M := M) (tr := tr) (H := H) hx (c.play x) y
    have sp := B.spent_step x.1 (c.play x) y ho
    have h1 := ih (next τ M tr H x (c.play x) y) (R + τ.pay x.1 (c.play x) y) (by rw [en]) (by rw [en]; exact E.step _ y hs) (by rw [en]; exact hz)
      (by rw [en]; exact B.older_step _ _ y ho) (by rw [en]; dsimp only; rw [sp]; exact add_nonneg hs0 (B.gain_nonneg _ _ _))
      (add_nonneg hR (τ.pay_nonneg _ _ _)) (by rw [en]; have := E.cap_step (c.play x) y hs; dsimp only; linarith) hy
    have a0 := start_nonneg (H := H) (C := C) B sh0 hκ (next τ M tr H x (c.play x) y)
    have e1 : (next τ M tr H x (c.play x) y).1 = τ.move x.1 (c.play x) y := by rw [en]
    have e2 : (next τ M tr H x (c.play x) y).2.1 = M.upd x.2.1 x.1 (c.play x) y := by rw [en]
    rw [e1] at h1
    rw [show B.spent z (next τ M tr H x (c.play x) y).2.1 = _ by rw [e2, sp]] at h1
    rw [← add_assoc R]
    linarith

include hC hκ hk hℓ htr sh_meas sh0 in
/-- **Episode by episode.** Any `b` that the critic claims at every start, up to `sh` and the memory's error, is paid for. -/
theorem holds (hH : 0 < H) (hbC : b ≤ C) (hopt : ∀ z, B.e z / (6 * κ) * C ≤ 1 → b ≤ c.V z H s0 + sh z + B.e z / κ * (C ^ 2 / 8)) (q : ℕ) :
    Holds c B tr sh b q := by
  induction q with
  | zero => intro x _; simp
  | succ q ih =>
    intro x hx
    obtain ⟨j, rfl⟩ : ∃ j, H = j + 1 := ⟨H - 1, by omega⟩
    obtain ⟨h1, h2, h3⟩ := hx
    have hV : ∀ z, c.V z (j + 1) x.1 = c.V z (j + 1) s0 := fun z => by rw [h1]
    have ez := B.e_pos x.2.1
    have on : E.on (j + 1) x.1 := h1 ▸ E.start
    set η := B.e x.2.1 / (6 * κ) with hη
    have ea : C ^ 2 / (6 * κ) * B.e x.2.1 = η * C ^ 2 := by rw [hη]; ring
    have en : (q + 1) * (j + 1) = q * (j + 1) + (j + 1) := by ring
    rw [en]
    by_cases hfin : life tr c T (charge c B sh) (q * (j + 1) + (j + 1)) x = ∞
    · rw [hfin]; exact le_top
    rw [ENNReal.ofReal_le_iff_le_toReal hfin]
    rcases le_or_gt (η * C) 1 with hc | hc
    · have g := claim sh_meas sh0 hC hκ hk hℓ htr ih hη hc j x 0 h3 on h2 (h2 ▸ B.older_refl _) (h2 ▸ (B.spent_self _).ge) le_rfl
        (by rw [zero_add]; exact E.cap_le on) hfin
      have o := hopt x.2.1 hc
      have b := le_bent (η := η) (C := C) (by rw [hη]; positivity) (0 + c.V x.2.1 (j + 1) x.1)
      rw [ite_eq_left h3, B.spent_self, ea] at g
      have e2 : B.e x.2.1 / κ * (C ^ 2 / 8) = 3 / 4 * (η * C ^ 2) := by rw [hη]; field_simp; ring
      rw [e2, ← hV] at o
      push_cast at g o ⊢; linarith
    · have f := (ENNReal.toReal_mono hfin (life_floor htr ih j x h3 on))
      have cn := charge_nonneg c B sh0 hC hκ hk hℓ x
      rw [ENNReal.toReal_add (by finiteness) (by finiteness), ENNReal.toReal_ofReal cn] at f
      have h2' : (q : ℝ) * b ≤ (ENNReal.ofReal (q * b)).toReal := by rw [ENNReal.toReal_ofReal']; exact le_max_left _ _
      have b2 : C ≤ η * C ^ 2 := by nlinarith
      have b3 : C ^ 2 / (6 * κ) * B.e x.2.1 ≤ charge c B sh x := by
        have a1 := (over_mem c hC.le x.2.2.1 (x.2.2.2 - 1) x.1).1
        have a2 := B.lack_nonneg x.2.2.1 x.1 (c.play x)
        have a3 := B.gain_nonneg x.2.1 x.1 (c.play x)
        have a5 := (B.e_pos x.2.2.1).le
        have a6 : 0 ≤ 16 * κ / B.e x.2.2.1 * B.lack x.2.2.1 x.1 (c.play x) := by positivity
        have a7 : 0 ≤ (18 * k + C / ℓ) * B.gain x.2.1 x.1 (c.play x) := by positivity
        have a8 := sh0 x.2.1
        unfold charge; rw [ite_eq_left h3]; linarith
      push_cast; linarith

end Life

/-! ### 3. Optimism along one plan, when the model may not fit -/

section Path

/-- What the plan `g` earns in `T` when every step costs `q`, and no state is worth less than nothing. -/
noncomputable def net (τ : Task S A Y) (T : Kernel (S × A) Y) (g : ℕ → S → A) (q : ℕ → S → ℝ) : ℕ → S → ℝ
  | 0, _ => 0
  | h + 1, s => max 0 (∫ y, (τ.pay s (g h s) y + net τ T g q h (τ.move s (g h s) y)) ∂(T (s, g h s)) - q h s)

/-- The cost `q`, added up along the path of `g` through the world `T`. -/
noncomputable def toll (τ : Task S A Y) (T : Kernel (S × A) Y) (g : ℕ → S → A) (q : ℕ → S → ℝ) : ℕ → S → ℝ
  | 0, _ => 0
  | h + 1, s => q h s + ∫ y, toll τ T g q h (τ.move s (g h s) y) ∂(T (s, g h s))

variable [IsMarkovKernel T] [Finite A] [Nonempty A] {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) {q : ℕ → S → ℝ} (mq : ∀ h, Measurable (q h)) (q0 : ∀ h s, 0 ≤ q h s)
  (qC : ∀ h s, q h s ≤ C)

include hg in
lemma along_meas {f : S → ℝ} (hf : Measurable f) (h : ℕ) : Measurable fun s => ∫ y, f (τ.move s (g h s) y) ∂(T (s, g h s)) := by
  have w : Measurable fun q : S × Y => ((q.1, g h q.1), q.2) := (measurable_fst.prodMk ((hg h).comp measurable_fst)).prodMk measurable_snd
  exact ((hf.comp (τ.move_meas.comp w)).stronglyMeasurable.integral_kernel_prod_right'
    (κ := T.comap (fun s => (s, g h s)) (measurable_id.prodMk (hg h)))).measurable

include hg mq q0 in
lemma net_mem : ∀ h, Measurable (net τ T g q h) ∧ ∀ s, 0 ≤ net τ T g q h s ∧ net τ T g q h s ≤ h * τ.top
  | 0 => ⟨measurable_const, fun s => by simp [net]⟩
  | h + 1 => by
    obtain ⟨m, b⟩ := net_mem h
    have w : Measurable fun q : S × Y => ((q.1, g h q.1), q.2) := (measurable_fst.prodMk ((hg h).comp measurable_fst)).prodMk measurable_snd
    have mm : Measurable fun r : S × Y => τ.pay r.1 (g h r.1) r.2 + net τ T g q h (τ.move r.1 (g h r.1) r.2) :=
      (τ.pay_meas.comp w).add (m.comp (τ.move_meas.comp w))
    refine ⟨measurable_const.max ((mm.stronglyMeasurable.integral_kernel_prod_right'
      (κ := T.comap (fun s => (s, g h s)) (measurable_id.prodMk (hg h)))).measurable.sub (mq h)), fun s => ⟨le_max_left _ _, ?_⟩⟩
    have t0 := top_nonneg τ T (s, g h s)
    refine max_le (by positivity) ((sub_le_self _ (q0 h s)).trans ?_)
    refine (mean_mem' (mm.comp (f := fun y => (s, y)) (measurable_const.prodMk measurable_id))
        (fun y => add_nonneg (τ.pay_nonneg _ _ _) (b _).1) fun y => ?_).2
    have := (b (τ.move s (g h s) y)).2; have := τ.pay_le s (g h s) y; simp only [Function.comp]; push_cast; linarith

include hg mq q0 in
lemma net_le_cap (E : Rounds τ H s0 C) : ∀ h s, E.on h s → net τ T g q h s ≤ E.cap h s
  | 0, s, _ => E.cap_nonneg 0 s
  | h + 1, s, hs => by
    have m := net_mem (τ := τ) (T := T) hg mq q0 h
    refine max_le (E.cap_nonneg _ _) ((sub_le_self _ (q0 h s)).trans ?_)
    exact (mean_mem' ((pay_meas' s _).add (m.1.comp (move_meas' s _))) (fun y => add_nonneg (τ.pay_nonneg _ _ _) (m.2 _).1)
      fun y => (add_le_add_right (net_le_cap E h _ (E.step _ y hs)) _).trans (E.cap_step _ y hs)).2

include hg mq q0 qC in
lemma toll_mem : ∀ h, Measurable (toll τ T g q h) ∧ ∀ s, 0 ≤ toll τ T g q h s ∧ toll τ T g q h s ≤ h * C
  | 0 => ⟨measurable_const, fun s => by simp [toll]⟩
  | h + 1 => by
    obtain ⟨m, b⟩ := toll_mem h
    refine ⟨(mq h).add (along_meas hg m h), fun s => ?_⟩
    have h1 := mean_mem' (μ := T (s, g h s)) (m.comp (move_meas' (τ := τ) s (g h s))) (fun y => (b _).1) fun y => (b _).2
    have := q0 h s; have := qC h s
    simp only [Function.comp] at h1
    unfold toll; push_cast; constructor <;> linarith [h1.1, h1.2]

include hg mq q0 qC in
/-- Stopping the count at zero can only help. -/
lemma worth_le_net : ∀ h s, worth τ T g h s ≤ net τ T g q h s + toll τ T g q h s
  | 0, s => by simp [worth, net, toll]
  | h + 1, s => by
    have wm := worth_mem (τ := τ) (T := T) hg h
    have nm := net_mem (τ := τ) (T := T) hg mq q0 h
    have tm := toll_mem (τ := τ) (T := T) hg mq q0 qC h
    have mo := move_meas' (τ := τ) s (g h s)
    have ip := pay_int (τ := τ) (T := T) s (g h s)
    have i1 : Integrable (fun y => worth τ T g h (τ.move s (g h s) y)) (T (s, g h s)) := bdd_int (wm.1.comp mo) fun y => by
      rw [abs_of_nonneg (wm.2 _).1]; exact (wm.2 _).2
    have i2 : Integrable (fun y => net τ T g q h (τ.move s (g h s) y)) (T (s, g h s)) := bdd_int (nm.1.comp mo) fun y => by
      rw [abs_of_nonneg (nm.2 _).1]; exact (nm.2 _).2
    have i3 : Integrable (fun y => toll τ T g q h (τ.move s (g h s) y)) (T (s, g h s)) := bdd_int (tm.1.comp mo) fun y => by
      rw [abs_of_nonneg (tm.2 _).1]; exact (tm.2 _).2
    have h1 := integral_mono (ip.add i1) ((ip.add i2).add i3) fun y => by
      have := worth_le_net h (τ.move s (g h s) y); simp only [Pi.add_apply]; linarith
    rw [integral_add' (ip.add i2) i3] at h1
    have h2 := le_max_right 0 (∫ y, (τ.pay s (g h s) y + net τ T g q h (τ.move s (g h s) y)) ∂(T (s, g h s)) - q h s)
    unfold worth net toll
    simp only [Pi.add_apply] at h1
    linarith

/-- `1 - exp (-t)` is at least `t / 7` up to `t = 6`. -/
lemma seventh_le {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 6) : t / 7 ≤ 1 - Real.exp (-t) := by
  have h : Real.exp (-t) ≤ (1 + t)⁻¹ := by
    rw [Real.exp_neg]; exact inv_anti₀ (by linarith) (by linarith [Real.add_one_le_exp t])
  have : (1 + t)⁻¹ ≤ 1 - t / 7 := by rw [inv_le_iff_one_le_mul₀ (by linarith)]; nlinarith
  linarith

/-- A step whose model is off by `x` in relative entropy costs at most `16 x / η`, and never more than everything. -/
lemma lack_cost {η x r w : ℝ} (hC : 0 < C) (hη : 0 < η) (hηC : η * C ≤ 6) (hx : 0 ≤ x) (hr : 0 ≤ r) (hw : 0 ≤ w) (hrw : r + w ≤ C)
    (hq : 16 / η * x ≤ w) :
    Real.exp x * (1 - (r + w) / C * (1 - Real.exp (-(η * C)))) ≤ 1 - (r + (w - 16 / η * x)) / C * (1 - Real.exp (-(η * C))) := by
  have t0 : 0 < η * C := by positivity
  have hK := seventh_le t0.le hηC
  have K1 : 1 - Real.exp (-(η * C)) ≤ 1 := by linarith [Real.exp_pos (-(η * C))]
  set Kc := 1 - Real.exp (-(η * C))
  have x1 : x ≤ 3 / 8 := by
    have h1 := mul_le_mul_of_nonneg_left hq hη.le
    have h2 : η * (16 / η * x) = 16 * x := by field_simp
    have h3 : η * w ≤ 6 := (mul_le_mul_of_nonneg_left (by linarith) hη.le).trans hηC
    linarith
  have h1 := exp_le_cubic (x := x) (by rw [abs_of_nonneg hx]; linarith)
  have h2 : Real.exp x ≤ 1 + 5 / 4 * x := by nlinarith
  have f0 : 0 ≤ (r + w) / C * Kc := mul_nonneg (div_nonneg (by linarith) hC.le) (by linarith)
  have f1 : (r + w) / C * Kc ≤ 1 := by
    have : (r + w) / C ≤ 1 := (div_le_one hC).2 hrw
    calc (r + w) / C * Kc ≤ 1 * 1 := mul_le_mul this K1 (by linarith) zero_le_one
      _ = 1 := one_mul 1
  have h3 : 5 / 4 * x ≤ 16 / η * x / C * Kc := by
    have e : 16 / η * x / C * (η * C / 7) = 16 / 7 * x := by field_simp
    have := mul_le_mul_of_nonneg_left hK (show 0 ≤ 16 / η * x / C by positivity)
    rw [e] at this; linarith
  have h4 : Real.exp x * (1 - (r + w) / C * Kc) ≤ (1 - (r + w) / C * Kc) + 5 / 4 * x := by
    have := mul_le_mul_of_nonneg_right h2 (sub_nonneg.2 f1)
    nlinarith
  refine h4.trans (le_of_sub_nonneg ?_)
  have e : 1 - (r + (w - 16 / η * x)) / C * Kc - (1 - (r + w) / C * Kc + 5 / 4 * x) = 16 / η * x / C * Kc - 5 / 4 * x := by ring
  rw [e]; linarith

include hg mq q0 in
/-- The claim, seen through an exponential, is on the right side of the truth, less the cost `q` of what the model gets wrong on the path. -/
lemma optimism_exp (c : Claims τ M E) (hC : 0 < C) {z : Z} {K x : S → A → ℝ} {η : ℝ} (hη : 0 < η) (hηC : η * C ≤ 6)
    (hK : ∀ s a, Stand (M.guess (z, (s, a))) (T (s, a)) (K s a)) (x0 : ∀ s a, 0 ≤ x s a) (hb : ∀ s a, K s a ≤ η * M.bonus z s a + x s a)
    (hq : ∀ h s, min C (16 / η * x s (g h s)) ≤ q h s)
    (hl : ∀ h s, E.on (h + 1) s → min (E.cap (h + 1) s) (target τ M c.V z h s (g h s)) ≤ c.V z (h + 1) s) :
    ∀ h s R, E.on h s → 0 ≤ R → R + E.cap h s ≤ C →
      Real.exp (-(η * (R + c.V z h s))) ≤ 1 - (R + net τ T g q h s) / C * (1 - Real.exp (-(η * C))) := by
  have K0 : 0 ≤ 1 - Real.exp (-(η * C)) := sub_nonneg.2 (Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_pos hη hC).le))
  have nm := fun h => net_mem (τ := τ) (T := T) hg mq q0 h
  have nc := net_le_cap (T := T) hg mq q0 E
  intro h
  induction h with
  | zero =>
    intro s R hs hR hRC
    have := chord (η := η) hC hR ((le_add_of_nonneg_right (E.cap_nonneg 0 s)).trans hRC)
    simpa [c.V_zero, net] using this
  | succ h ih =>
    intro s R hs hR hRC
    have hl := hl h s hs
    have hqs := hq h s
    have ncs := nc (h + 1) s hs
    have n0 := ((nm (h + 1)).2 s).1
    have V0 := c.V_nonneg z (h + 1) s
    have Vc := c.V_cap z hs
    -- what follows when the claim itself already covers `net`
    have direct : net τ T g q (h + 1) s ≤ c.V z (h + 1) s →
        Real.exp (-(η * (R + c.V z (h + 1) s))) ≤ 1 - (R + net τ T g q (h + 1) s) / C * (1 - Real.exp (-(η * C))) := fun hle =>
      (Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left (by linarith) hη.le))).trans (chord (η := η) hC (add_nonneg hR n0) (by linarith))
    set a := g h s with ha
    rcases min_le_iff.1 hl with hl | hl
    · exact direct (ncs.trans hl)
    · have ib : Integrable (fun y => τ.pay s a y + net τ T g q h (τ.move s a y)) (T (s, a)) := by
        refine bdd_int ((pay_meas' s a).add ((nm h).1.comp (move_meas' s a))) (B := τ.top + h * τ.top) fun y => ?_
        rw [abs_of_nonneg (add_nonneg (τ.pay_nonneg _ _ _) ((nm h).2 _).1)]
        exact add_le_add (τ.pay_le _ _ _) ((nm h).2 _).2
      set w := ∫ y, (τ.pay s a y + net τ T g q h (τ.move s a y)) ∂(T (s, a)) with hw
      have wC : R + w ≤ C := by
        have : w ≤ E.cap (h + 1) s := (mean_mem' (μ := T (s, a)) ((pay_meas' s a).add ((nm h).1.comp (move_meas' s a))) (fun y => add_nonneg (τ.pay_nonneg _ _ _) ((nm h).2 _).1)
          fun y => (add_le_add_right (nc h _ (E.step a y hs)) _).trans (E.cap_step a y hs)).2
        linarith
      have w0 : 0 ≤ w := integral_nonneg fun y => add_nonneg (τ.pay_nonneg _ _ _) ((nm h).2 _).1
      have en : net τ T g q (h + 1) s = max 0 (w - q h s) := rfl
      rcases le_or_gt w (q h s) with hwq | hwq
      · exact direct (by rw [en, max_eq_left (by linarith)]; exact V0)
      have hx' : 16 / η * x s a ≤ q h s := by
        rcases min_le_iff.1 hqs with h1 | h1
        · linarith
        · exact h1
      set f0 : Y → ℝ := fun y => τ.pay s a y + c.V z h (τ.move s a y) with hf0
      have mg : Measurable f0 := (pay_meas' s a).add ((V_meas' c z h).comp (move_meas' s a))
      have g0 : ∀ y, 0 ≤ f0 y := fun y => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)
      have g1 : ∀ y, f0 y ≤ τ.top + C := fun y => add_le_add (τ.pay_le _ _ _) (c.V_le _ _ _)
      let f : Y → ℝ := fun y => -(η * (R + f0 y))
      have mf : Measurable f := ((mg.const_add _).const_mul η).neg
      have fb : ∀ y, |f y| ≤ η * (R + (τ.top + C)) := fun y => by
        rw [abs_neg, abs_of_nonneg (mul_nonneg hη.le (by have := g0 y; linarith))]
        exact mul_le_mul_of_nonneg_left (by have := g1 y; linarith) hη.le
      have s1 := hK s a f mf _ fb
      have ig : Integrable f0 (M.guess (z, (s, a))) := bdd_int mg fun y => by rw [abs_of_nonneg (g0 y)]; exact g1 y
      have e1 : ∫ y, f y ∂(M.guess (z, (s, a))) = -(η * (R + ∫ y, f0 y ∂(M.guess (z, (s, a))))) := by
        simp only [f]
        rw [integral_neg, integral_const_mul, integral_add (integrable_const _) ig]; simp
      have f0' : ∀ y, f y ≤ 0 := fun y => neg_nonpos.2 (mul_nonneg hη.le (by have := g0 y; linarith))
      have pos : 0 < ∫ y, Real.exp (f y) ∂(T (s, a)) :=
        (Real.exp_pos _).trans_le (mean_mem' mf.exp (fun y => Real.exp_le_exp.2 (abs_le.1 (fb y)).1) fun y => Real.exp_le_one_iff.2 (f0' y)).1
      have ie : Integrable (fun y => Real.exp (f y)) (T (s, a)) := bdd_int mf.exp (B := 1) fun y => by
        rw [abs_of_pos (Real.exp_pos _)]; exact Real.exp_le_one_iff.2 (f0' y)
      have s2 : -(η * (R + c.V z (h + 1) s)) ≤ x s a + Real.log (∫ y, Real.exp (f y) ∂(T (s, a))) := by
        have h1 := hb s a
        have h2 : target τ M c.V z h s a = ∫ y, f0 y ∂(M.guess (z, (s, a))) + M.bonus z s a := rfl
        rw [h2] at hl; rw [e1] at s1
        have h3 := mul_le_mul_of_nonneg_left hl hη.le
        linarith
      have s3 := Real.exp_le_exp.2 s2
      rw [Real.exp_add, Real.exp_log pos] at s3
      have i6 : Integrable (fun y => R + (τ.pay s a y + net τ T g q h (τ.move s a y))) (T (s, a)) := (integrable_const R).add ib
      have i5 : Integrable (fun y => (R + (τ.pay s a y + net τ T g q h (τ.move s a y))) / C * (1 - Real.exp (-(η * C)))) (T (s, a)) :=
        (i6.div_const C).mul_const _
      have i2 : Integrable (fun y => 1 - (R + (τ.pay s a y + net τ T g q h (τ.move s a y))) / C * (1 - Real.exp (-(η * C)))) (T (s, a)) :=
        (integrable_const _).sub i5
      have s4 : ∫ y, Real.exp (f y) ∂(T (s, a)) ≤ 1 - (R + w) / C * (1 - Real.exp (-(η * C))) := by
        refine (integral_mono ie i2 fun y => ?_).trans (le_of_eq ?_)
        · have := ih (τ.move s a y) (R + τ.pay s a y) (E.step a y hs) (add_nonneg hR (τ.pay_nonneg _ _ _)) (by
            have := E.cap_step a y hs; linarith)
          have e : f y = -(η * (R + τ.pay s a y + c.V z h (τ.move s a y))) := by simp only [f, hf0]; ring
          dsimp only; rw [e, ← add_assoc]; exact this
        · rw [integral_sub (integrable_const _) i5, integral_mul_const, integral_div, integral_add (integrable_const R) ib]
          simp [hw]
      refine s3.trans ((mul_le_mul_of_nonneg_left s4 (Real.exp_pos _).le).trans ((lack_cost hC hη hηC (x0 s a) hR w0 wC (hx'.trans hwq.le)).trans ?_))
      rw [en, max_eq_right (by linarith)]
      exact sub_le_sub_left (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (by linarith) hC.le) K0) _

include hg mq q0 qC in
/-- **Optimism along one plan, for a model that may not fit.** What the critic claims at the start falls below what the plan `g` earns in the true
world by at most three things: the critic's shortfall on the path of `g` through the world the memory predicts, the misfit on the path of `g`
through the true world, and the memory's price. -/
theorem optimism_path (c : Claims τ M E) (hC : 0 < C) (hcap : ∀ h, Measurable (E.cap h)) {z : Z} {K x : S → A → ℝ} {η : ℝ} (hη : 0 < η)
    (hηC : η * C ≤ 6) (hK : ∀ s a, Stand (M.guess (z, (s, a))) (T (s, a)) (K s a)) (x0 : ∀ s a, 0 ≤ x s a)
    (hb : ∀ s a, K s a ≤ η * M.bonus z s a + x s a) (hq : ∀ h s, min C (16 / η * x s (g h s)) ≤ q h s) :
    worth τ T g H s0 ≤ c.V z H s0 + (c.short g z H s0 + toll τ T g q H s0) + η * (C ^ 2 / 8) := by
  have h := optimism_exp (T := T) hg mq q0 (plannedClaims (M := M) (E := E) hg hC.le hcap) hC (z := z) hη hηC hK x0 hb hq (fun h s hs =>
    le_min ((min_le_left _ _).trans (E.cap_le hs)) le_rfl) H s0 0 E.start le_rfl (by rw [zero_add]; exact E.cap_le E.start)
  change Real.exp (-(η * (0 + planned M E g z H s0))) ≤ _ at h
  have nn := ((net_mem (τ := τ) (T := T) hg mq q0 H).2 s0).1
  have ncap := (net_le_cap (T := T) hg mq q0 E H s0 E.start).trans (E.cap_le E.start)
  rw [zero_add, zero_add] at h
  have h2 := h.trans (DensityModel.coin_le (div_nonneg nn hC.le) ((div_le_one hC).2 ncap) (η * C))
  have h3 := Real.exp_le_exp.1 h2
  have e : net τ T g q H s0 / C * (η * C) = η * net τ T g q H s0 := by field_simp
  rw [e] at h3
  have h4 : net τ T g q H s0 ≤ planned M E g z H s0 + η * (C ^ 2 / 8) := by
    refine le_of_mul_le_mul_left ?_ hη
    linarith [show (η * C) ^ 2 / 8 = η * (η * (C ^ 2 / 8)) by ring]
  have h5 := planned_le (M := M) (E := E) hg c hC.le hcap z H s0
  have h6 := worth_le_net (T := T) (τ := τ) hg mq q0 qC H s0
  linarith

end Path

end General

section General

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]
  {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C κ k ℓ : ℝ} {E : Rounds τ H s0 C} {T : Kernel (S × A) Y}

/-! ### 4. The bill, split up -/

/-- `f` of the live memory at the start of an episode, nothing at other steps. -/
def dawn (H : ℕ) (f : Z → ℝ≥0∞) (x : Full S Z) : ℝ≥0∞ := if x.2.2.2 = H then f x.2.1 else 0

lemma dawn_meas {f : Z → ℝ≥0∞} (hf : Measurable f) (H : ℕ) : Measurable (dawn (S := S) H f) :=
  Measurable.ite (measurable_snd.snd.snd (MeasurableSet.singleton H)) (hf.comp measurable_snd.fst) measurable_const

lemma after_clock (tr : Z → Z) (hH : 0 < H) {x0 : Full S Z} (h0 : x0.2.2.2 = H) :
    ∀ n (h : Hist A (ℝ × Y) n), (after τ M tr H x0 n h).2.2.2 = H - n % H
  | 0, _ => by simp [after, h0]
  | n + 1, h => by
    have ih := after_clock tr hH h0 n (Fin.init h)
    have hl := Nat.mod_lt n hH
    rw [after]
    unfold next
    rw [Nat.add_mod]
    rcases Nat.lt_or_ge 1 H with h1 | h1
    · rw [Nat.mod_eq_of_lt h1]
      split_ifs with hc
      · rw [ih] at hc
        have : n % H + 1 = H := by omega
        rw [this, Nat.mod_self, Nat.sub_zero]
      · rw [ih] at hc
        dsimp only
        rw [ih, Nat.mod_eq_of_lt (a := n % H + 1) (b := H) (by omega)]; omega
    · obtain rfl : H = 1 := by omega
      simp [ih, Nat.mod_one]

variable [IsMarkovKernel T] (c : Claims τ M E) {tr : Z → Z} (htr : Measurable tr)

/-- A sum over episode starts, said with the law of histories. -/
lemma walk_dawn (hH : 0 < H) {f : Z → ℝ≥0∞} (hf : Measurable f) {x0 : Full S Z} (h0 : x0.2.2.2 = H) (N : ℕ) :
    walk tr c T (dawn H f) (N * H) x0 =
      ∑ e ∈ Finset.range N, ∫⁻ h, f (after τ M tr H x0 (e * H) h).2.1 ∂((real τ T).law x0.1 (agent c htr x0) (e * H)) := by
  rw [walk_eq htr c T (dawn_meas hf H)]
  induction N with
  | zero => simp
  | succ N ih =>
    rw [Nat.succ_mul, Finset.sum_range_add, ih, Finset.sum_range_succ]
    congr 1
    rw [Finset.sum_eq_single 0]
    · refine lintegral_congr fun h => ?_
      have : (after τ M tr H x0 (N * H + 0) h).2.2.2 = H := by rw [after_clock tr hH h0]; simp
      unfold dawn; rw [ite_eq_left this]; rfl
    · intro j hj hj0
      have hj := Finset.mem_range.1 hj
      refine (lintegral_congr fun h => ?_).trans lintegral_zero
      have : (after τ M tr H x0 (N * H + j) h).2.2.2 ≠ H := by rw [after_clock tr hH h0, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hj]; omega
      unfold dawn; rw [ite_eq_right this]
    · intro h; exact absurd (Finset.mem_range.2 hH) h

/-- **The loss is at most the bill**, for any trainer, and for any `b` per episode that the critic claims at every start up to `sh` and the
memory's error. -/
theorem bill (B : Book M T κ k ℓ) {sh : Z → ℝ} (sh_meas : Measurable sh) (sh0 : ∀ z, 0 ≤ sh z) (hC : 0 < C) (hκ : 0 < κ) (hk : 0 ≤ k) (hℓ : 0 < ℓ)
    (hH : 0 < H) {b : ℝ} (hbC : b ≤ C) (hopt : ∀ z, B.e z / (6 * κ) * C ≤ 1 → b ≤ c.V z H s0 + sh z + B.e z / κ * (C ^ 2 / 8)) (z0 : Z) (N : ℕ) :
    ENNReal.ofReal (N * b) ≤ ENNReal.ofReal ((real τ T).ret s0 (agent c htr (s0, z0, z0, H)) Prod.fst 1 (N * H))
      + walk tr c T (fun x => ENNReal.ofReal (2 * c.over x.2.2.1 (x.2.2.2 - 1) x.1)) (N * H) (s0, z0, z0, H)
      + walk tr c T (fun x => ENNReal.ofReal (16 * κ / B.e x.2.2.1 * B.lack x.2.2.1 x.1 (c.play x))) (N * H) (s0, z0, z0, H)
      + ENNReal.ofReal (18 * k + C / ℓ) * walk tr c T (fun x => ENNReal.ofReal (B.gain x.2.1 x.1 (c.play x))) (N * H) (s0, z0, z0, H)
      + ENNReal.ofReal (C ^ 2 / (6 * κ)) * walk tr c T (dawn H fun z => ENNReal.ofReal (B.e z)) (N * H) (s0, z0, z0, H)
      + walk tr c T (dawn H fun z => ENNReal.ofReal (sh z)) (N * H) (s0, z0, z0, H) := by
  have h1 := holds sh_meas sh0 hC hκ hk hℓ htr hH hbC hopt N (s0, z0, z0, H) ⟨rfl, rfl, rfl⟩
  refine h1.trans (le_of_eq ?_)
  have mch := charge_meas (H := H) (C := C) c B sh_meas
  have p1 : Measurable fun x : Full S Z => (x.2.2.1, (x.1, c.play x)) := measurable_snd.snd.fst.prodMk (measurable_fst.prodMk (play_meas c))
  have p2 : Measurable fun x : Full S Z => (x.2.1, (x.1, c.play x)) := measurable_snd.fst.prodMk (measurable_fst.prodMk (play_meas c))
  have h1 : Measurable fun x : Full S Z => c.over x.2.2.1 (x.2.2.2 - 1) x.1 := by
    have h := ((err_meas c).sub (c.under_meas.comp measurable_snd.snd.fst)).div_const 2
    have e : (fun x : Full S Z => c.over x.2.2.1 (x.2.2.2 - 1) x.1) = fun x => (c.err - c.under ∘ fun a : Full S Z => a.2.2.1) x / 2 := by
      funext x; simp only [Claims.err, Pi.sub_apply, Function.comp]; ring
    rw [e]; exact h
  have h2 : Measurable fun x : Full S Z => B.lack x.2.2.1 x.1 (c.play x) := B.lack_meas.comp p1
  have h3 : Measurable fun x : Full S Z => B.gain x.2.1 x.1 (c.play x) := B.gain_meas.comp p2
  have e1 : Measurable fun x : Full S Z => B.e x.2.2.1 := B.e_meas.comp measurable_snd.snd.fst
  let f1 : Full S Z → ℝ≥0∞ := fun x => ENNReal.ofReal (2 * c.over x.2.2.1 (x.2.2.2 - 1) x.1)
  let f2 : Full S Z → ℝ≥0∞ := fun x => ENNReal.ofReal (16 * κ / B.e x.2.2.1 * B.lack x.2.2.1 x.1 (c.play x))
  let f3 : Full S Z → ℝ≥0∞ := fun x => ENNReal.ofReal (B.gain x.2.1 x.1 (c.play x))
  let f4 : Full S Z → ℝ≥0∞ := dawn H fun z => ENNReal.ofReal (B.e z)
  let f5 : Full S Z → ℝ≥0∞ := dawn H fun z => ENNReal.ofReal (sh z)
  have m1 : Measurable f1 := (h1.const_mul 2).ennreal_ofReal
  have m2 : Measurable f2 := ((e1.const_div _).mul h2).ennreal_ofReal
  have m3 : Measurable f3 := h3.ennreal_ofReal
  have m4 : Measurable f4 := dawn_meas B.e_meas.ennreal_ofReal H
  have m5 : Measurable f5 := dawn_meas sh_meas.ennreal_ofReal H
  have lam0 : 0 ≤ 18 * k + C / ℓ := by positivity
  have cC : 0 ≤ C ^ 2 / (6 * κ) := by positivity
  have split : (fun x => ENNReal.ofReal (charge c B sh x) + wage c T x) = fun x =>
      wage c T x + (f1 x + (f2 x + (ENNReal.ofReal (18 * k + C / ℓ) * f3 x + (ENNReal.ofReal (C ^ 2 / (6 * κ)) * f4 x + f5 x)))) := by
    funext x
    have a1 := (over_mem c hC.le x.2.2.1 (x.2.2.2 - 1) x.1).1
    have a2 := B.lack_nonneg x.2.2.1 x.1 (c.play x)
    have a3 := B.gain_nonneg x.2.1 x.1 (c.play x)
    have a5 := (B.e_pos x.2.2.1).le
    have a6 : 0 ≤ 16 * κ / B.e x.2.2.1 * B.lack x.2.2.1 x.1 (c.play x) := by positivity
    have a4 := start_nonneg (H := H) (C := C) B sh0 hκ x
    have e4 : ENNReal.ofReal (if x.2.2.2 = H then C ^ 2 / (6 * κ) * B.e x.2.1 + sh x.2.1 else 0) = ENNReal.ofReal (C ^ 2 / (6 * κ)) * f4 x + f5 x := by
      simp only [f4, f5, dawn]
      split_ifs
      · rw [ENNReal.ofReal_add (mul_nonneg cC (B.e_pos _).le) (sh0 _), ENNReal.ofReal_mul cC]
      · simp
    unfold charge
    rw [ENNReal.ofReal_add (by positivity) a4, ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_add (by positivity) a6, e4,
      ENNReal.ofReal_mul lam0]
    simp only [f1, f2, f3]; ring
  unfold life
  rw [split]
  have m45 : Measurable fun x => ENNReal.ofReal (C ^ 2 / (6 * κ)) * f4 x + f5 x := (m4.const_mul _).add m5
  have m345 : Measurable fun x => ENNReal.ofReal (18 * k + C / ℓ) * f3 x + (ENNReal.ofReal (C ^ 2 / (6 * κ)) * f4 x + f5 x) :=
    (m3.const_mul _).add m45
  have m2345 : Measurable fun x => f2 x + (ENNReal.ofReal (18 * k + C / ℓ) * f3 x + (ENNReal.ofReal (C ^ 2 / (6 * κ)) * f4 x + f5 x)) := m2.add m345
  have m12345 : Measurable fun x => f1 x + (f2 x + (ENNReal.ofReal (18 * k + C / ℓ) * f3 x + (ENNReal.ofReal (C ^ 2 / (6 * κ)) * f4 x + f5 x))) :=
    m1.add m2345
  have r := (ret_eq htr c T (s0, z0, z0, H) (N * H)).2
  rw [walk_add htr c T (wage_meas c T) m12345, walk_add htr c T m1 m2345, walk_add htr c T m2 m345,
    walk_add htr c T (m3.const_mul _) m45, walk_add htr c T (m4.const_mul _) m5, walk_mul htr c T m3, walk_mul htr c T m4, r]
  simp only [f1, f2, f3, f4, f5]
  ring

section Toll

variable [Finite A] [Nonempty A] {g : ℕ → S → A} (hg : ∀ h, Measurable (g h))

include hg in
lemma toll_meas {q : Z → ℕ → S → ℝ} (mq : ∀ h, Measurable fun p : Z × S => q p.1 h p.2) : ∀ h, Measurable fun p : Z × S => toll τ T g (q p.1) h p.2
  | 0 => measurable_const
  | h + 1 => by
    have w : Measurable fun q : (Z × S) × Y => ((q.1.2, g h q.1.2), q.2) :=
      (measurable_fst.snd.prodMk ((hg h).comp measurable_fst.snd)).prodMk measurable_snd
    have m : Measurable fun r : (Z × S) × Y => toll τ T g (q r.1.1) h (τ.move r.1.2 (g h r.1.2) r.2) :=
      (toll_meas mq h).comp (measurable_fst.fst.prodMk (τ.move_meas.comp w))
    exact (mq h).add (m.stronglyMeasurable.integral_kernel_prod_right' (κ := T.comap (fun p : Z × S => (p.2, g h p.2))
      (measurable_snd.prodMk ((hg h).comp measurable_snd)))).measurable

/-- `f`, added up along the path of `g` through the world `T`. -/
noncomputable def trail (τ : Task S A Y) (T : Kernel (S × A) Y) (g : ℕ → S → A) (f : S → A → ℝ) : ℕ → S → ℝ≥0∞
  | 0, _ => 0
  | h + 1, s => ENNReal.ofReal (f s (g h s)) + ∫⁻ y, trail τ T g f h (τ.move s (g h s) y) ∂(T (s, g h s))

include hg in
lemma trail_meas {f : Z → S → A → ℝ} (mf : Measurable fun p : Z × (S × A) => f p.1 p.2.1 p.2.2) :
    ∀ h, Measurable fun p : Z × S => trail τ T g (f p.1) h p.2
  | 0 => measurable_const
  | h + 1 => by
    have w : Measurable fun q : (Z × S) × Y => ((q.1.2, g h q.1.2), q.2) :=
      (measurable_fst.snd.prodMk ((hg h).comp measurable_fst.snd)).prodMk measurable_snd
    have m : Measurable fun r : (Z × S) × Y => trail τ T g (f r.1.1) h (τ.move r.1.2 (g h r.1.2) r.2) :=
      (trail_meas mf h).comp (f := fun r : (Z × S) × Y => (r.1.1, τ.move r.1.2 (g h r.1.2) r.2)) (measurable_fst.fst.prodMk (τ.move_meas.comp w))
    have k : Measurable fun p : Z × S => (p.1, (p.2, g h p.2)) := measurable_fst.prodMk (measurable_snd.prodMk ((hg h).comp measurable_snd))
    exact (mf.comp k).ennreal_ofReal.add (m.lintegral_kernel_prod_right' (κ := T.comap (fun p : Z × S => (p.2, g h p.2))
      (measurable_snd.prodMk ((hg h).comp measurable_snd))))

include hg in
lemma toll_le {q : ℕ → S → ℝ} {f : S → A → ℝ} {r : ℝ} (hr : 0 ≤ r) (mq : ∀ h, Measurable (q h)) (q0 : ∀ h s, 0 ≤ q h s) (qC : ∀ h s, q h s ≤ C)
    (mf : Measurable fun p : S × A => f p.1 p.2) (hq : ∀ h s, q h s ≤ r * f s (g h s)) :
    ∀ h s, ENNReal.ofReal (toll τ T g q h s) ≤ ENNReal.ofReal r * trail τ T g f h s
  | 0, s => by simp [toll, trail]
  | h + 1, s => by
    have tm := toll_mem (τ := τ) (T := T) hg mq q0 qC h
    have mo := move_meas' (τ := τ) s (g h s)
    have i3 : Integrable (fun y => toll τ T g q h (τ.move s (g h s) y)) (T (s, g h s)) := bdd_int (tm.1.comp mo) fun y => by
      rw [abs_of_nonneg (tm.2 _).1]; exact (tm.2 _).2
    have mt : Measurable fun y => trail τ T g f h (τ.move s (g h s) y) :=
      (trail_meas (Z := Unit) (τ := τ) (T := T) (f := fun _ => f) hg (mf.comp measurable_snd) h).comp
        (f := fun y => ((), τ.move s (g h s) y)) (measurable_const.prodMk mo)
    unfold toll trail
    rw [ENNReal.ofReal_add (q0 h s) (integral_nonneg fun y => (tm.2 _).1), mul_add, ← ENNReal.ofReal_mul hr]
    refine add_le_add (ENNReal.ofReal_le_ofReal (hq h s)) ?_
    rw [ofReal_integral_eq_lintegral_ofReal i3 (Filter.Eventually.of_forall fun y => (tm.2 _).1), ← lintegral_const_mul _ mt]
    exact lintegral_mono fun y => toll_le hr mq q0 qC mf hq h _

end Toll

end General

/-! ### 5. The KDA memory on features that a network learns -/

section KDA

variable {S A Θ Λ k m : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] [MeasurableSpace Λ] [Fintype k] [DecidableEq k]
  [Fintype m] [DecidableEq m]

/-- A memory `(P, S)`, the network `ϑ` whose features it is written in, and notes. -/
abbrev LBel (k m Θ Λ : Type*) [Fintype k] [DecidableEq k] := Bel k m (Θ × Λ)

/-- Notes that also carry the network, which no step changes. -/
def carryNet (Q : Notes S A (m → ℝ) Λ) : Notes (Θ × S) A (m → ℝ) (Θ × Λ) where
  note l s a y := (l.1, Q.note l.2 s.2 a y)
  note_meas := by
    have h1 : Measurable fun p : ((Θ × Λ) × ((Θ × S) × A)) × (m → ℝ) => p.1.1.1 := measurable_fst.fst.fst
    have h2 : Measurable fun p : ((Θ × Λ) × ((Θ × S) × A)) × (m → ℝ) => ((p.1.1.2, (p.1.2.1.2, p.1.2.2)), p.2) :=
      (measurable_fst.fst.snd.prodMk (measurable_fst.snd.fst.snd.prodMk measurable_fst.snd.snd)).prodMk measurable_snd
    exact h1.prodMk (Q.note_meas.comp h2)

lemma net_state_meas : Measurable fun p : LBel k m Θ Λ × (S × A) => (p.1, ((p.1.2.1, p.2.1), p.2.2)) := by
  have h1 : Measurable fun p : LBel k m Θ Λ × (S × A) => p.1.2.1 := measurable_fst.snd.fst
  exact measurable_fst.prodMk ((h1.prodMk measurable_snd.fst).prodMk measurable_snd.snd)

/-- The memory of BamdpFrozen, in the features `G.φ (ϑ, s) a` of the network `ϑ` it carries. A network is part of what `G` takes for the state. -/
noncomputable def learnMemo (G : Setup (Θ × S) A k m) (κ : ℝ) (hκ : 0 ≤ κ) (Q : Notes S A (m → ℝ) Λ) : Memo S A (m → ℝ) (LBel k m Θ Λ) where
  upd z s a y := (kdaMemo G κ hκ (carryNet Q)).upd z (z.2.1, s) a y
  upd_meas := by
    have h : Measurable fun p : (LBel k m Θ Λ × (S × A)) × (m → ℝ) => ((p.1.1, ((p.1.1.2.1, p.1.2.1), p.1.2.2)), p.2) :=
      (net_state_meas.comp measurable_fst).prodMk measurable_snd
    have t := (kdaMemo G κ hκ (carryNet Q)).upd_meas.comp h
    exact t
  guess := (kdaMemo G κ hκ (carryNet Q)).guess.comap _ net_state_meas
  markov := inferInstance
  bonus z s a := (kdaMemo G κ hκ (carryNet Q)).bonus z (z.2.1, s) a
  bonus_meas := by
    have h := (kdaMemo G κ hκ (carryNet Q)).bonus_meas.comp (net_state_meas (S := S) (A := A) (Θ := Θ) (Λ := Λ) (k := k) (m := m))
    exact h
  bonus_nonneg z s a := (kdaMemo G κ hκ (carryNet Q)).bonus_nonneg z (z.2.1, s) a

/-- Every mean outcome `μ s a` is linear in itself. -/
def self' (v : ℝ) (hv : 0 < v) (μ : S → A → m → ℝ) (hμ : Measurable fun p : S × A => μ p.1 p.2) : Setup S A m m where
  φ := μ
  φ_meas := hμ
  v := v
  v_pos := hv
  move s _ _ := s
  move_meas := measurable_fst.fst

/-- The true world: any mean outcome `μ s a`, plus Gaussian noise of variance `v` per output. No features appear. -/
noncomputable def truth (v : ℝ) (hv : 0 < v) (μ : S → A → m → ℝ) (hμ : Measurable fun p : S × A => μ p.1 p.2) : Kernel (S × A) (m → ℝ) :=
  world (self' v hv μ hμ) fun j => Pi.single j 1

instance (v : ℝ) (hv : 0 < v) (μ : S → A → m → ℝ) (hμ : Measurable fun p : S × A => μ p.1 p.2) : IsMarkovKernel (truth v hv μ hμ) := by
  unfold truth; infer_instance

/-- Independent normals with means `b`. -/
noncomputable def cloud (v : ℝ) (b y : m → ℝ) : ℝ := ∏ j, Belief.normal (b j) v (y j)

omit [DecidableEq k] [DecidableEq m] in
lemma lik_cloud {v : ℝ} (φ : k → ℝ) (W : m → k → ℝ) : Belief.lik v φ W = cloud v fun j => φ ⬝ᵥ W j := rfl

variable {v : ℝ} {hv : 0 < v} {μ : S → A → m → ℝ} {hμ : Measurable fun p : S × A => μ p.1 p.2}

lemma truth_integral (s : S) (a : A) (F : (m → ℝ) → ℝ) : ∫ y, F y ∂(truth v hv μ hμ (s, a)) = ∫ y, F y * cloud v (μ s a) y := by
  rw [truth, world_integral, lik_cloud]
  simp [self']

lemma truth_lintegral (s : S) (a : A) {F : (m → ℝ) → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ y, F y ∂(truth v hv μ hμ (s, a)) = ∫⁻ y, ENNReal.ofReal (cloud v (μ s a) y) * F y := by
  rw [truth, world, Kernel.comap_apply]
  have h := (model (self' v hv μ hμ)).lintegral_likK (fun j => Pi.single j 1) s a hF
  have e : ∀ y, (model (self' v hv μ hμ)).lik (fun j => Pi.single j 1) s a y = cloud v (μ s a) y := fun y => by
    change Belief.lik v (μ s a) (fun j => Pi.single j 1) y = _
    rw [lik_cloud]; simp
  simp only [e] at h
  exact h

/-- One dimension of features is enough for two given means. -/
def dot' (v : ℝ) (hv : 0 < v) : Setup Unit Unit Unit m where
  φ _ _ _ := 1
  φ_meas := measurable_const
  v := v
  v_pos := hv
  move s _ _ := s
  move_meas := measurable_fst.fst

/-- Two clouds with means `a` and `b`: the change of world costs `|a - b|² / (2 v)`. -/
lemma cloud_stand (hv : 0 < v) {P T : Measure (m → ℝ)} {a b : m → ℝ} (hP : ∀ F : (m → ℝ) → ℝ, ∫ y, F y ∂P = ∫ y, F y * cloud v a y)
    (hT : ∀ F : (m → ℝ) → ℝ, ∫ y, F y ∂T = ∫ y, F y * cloud v b y) : Stand P T ((2 * v)⁻¹ * ∑ j, (b j - a j) ^ 2) := by
  intro f hf B hB
  let z : Bel Unit m Unit := ((⟨1, PosDef.one⟩, fun _ j => a j), ())
  let Q : Notes Unit Unit (m → ℝ) Unit := ⟨fun _ _ _ _ => (), measurable_const⟩
  have h := gauss_stand (dot' v hv) 0 le_rfl Q (fun j _ => b j) z () () f hf B hB
  have e1 : ∫ y, f y ∂((kdaMemo (dot' v hv) 0 le_rfl Q).guess (z, ((), ()))) = ∫ y, f y * cloud v a y := by
    refine (world_integral (dot' v hv) (mean z) () () f).trans ?_
    rw [lik_cloud]; simp [dot', dotProduct, mean, z]
  have e2 : ∫ y, Real.exp (f y) ∂(world (dot' v hv) (fun j _ => b j) ((), ())) = ∫ y, Real.exp (f y) * cloud v b y := by
    rw [world_integral, lik_cloud]; simp [dot', dotProduct]
  rw [e1, e2] at h
  rw [hP, hT]
  refine h.trans (le_of_eq ?_)
  have e3 : ∀ j, (b j - a j) ^ 2 = (a j - b j) ^ 2 := fun j => by ring
  simp [swapCost, dot', dotProduct, mean, z, e3]

variable (G : Setup (Θ × S) A k m)

/-- The misfit: squared distance between the true mean outcome and the readout `W ϑ` of the features of the network `ϑ`. `W` is whatever
one likes to compare with; the agent does not know it. -/
noncomputable def misfit (μ : S → A → m → ℝ) (W : Θ → m → k → ℝ) (ϑ : Θ) (s : S) (a : A) : ℝ := ∑ j, (μ s a j - G.φ (ϑ, s) a ⬝ᵥ W ϑ j) ^ 2

lemma misfit_nonneg (μ : S → A → m → ℝ) (W : Θ → m → k → ℝ) (ϑ : Θ) (s : S) (a : A) : 0 ≤ misfit G μ W ϑ s a :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

include hμ in
lemma misfit_meas {W : Θ → m → k → ℝ} (hW : Measurable W) : Measurable fun p : Θ × (S × A) => misfit G μ W p.1 p.2.1 p.2.2 := by
  refine Finset.measurable_sum _ fun j _ => ?_
  have h0 : Measurable fun p : Θ × (S × A) => ((p.1, p.2.1), p.2.2) := (measurable_fst.prodMk measurable_snd.fst).prodMk measurable_snd.snd
  have h1 : Measurable fun p : Θ × (S × A) => G.φ (p.1, p.2.1) p.2.2 := G.φ_meas.comp h0
  have h2 : Measurable fun p : Θ × (S × A) => W p.1 j := (measurable_pi_apply j).comp (hW.comp measurable_fst)
  have h3 : Measurable fun p : Θ × (S × A) => μ p.2.1 p.2.2 := hμ.comp measurable_snd
  have h4 : Measurable fun p : Θ × (S × A) => μ p.2.1 p.2.2 j := (measurable_pi_apply j).comp h3
  exact (h4.sub (meas_dot h1 h2)).pow_const 2

/-- Squared distance of the memory from the readout `W ϑ`, for the network `ϑ` the memory is written in. -/
noncomputable def gap (W : Θ → m → k → ℝ) (z : LBel k m Θ Λ) : ℝ := off (W z.2.1) z

lemma gap_nonneg (W : Θ → m → k → ℝ) (z : LBel k m Θ Λ) : 0 ≤ gap W z := apart_nonneg z.1.1.2 _ _

lemma gap_meas [Nonempty k] {W : Θ → m → k → ℝ} (hW : Measurable W) : Measurable (gap W : LBel k m Θ Λ → ℝ) := by
  have h1 : Measurable fun z : LBel k m Θ Λ => W z.2.1 := hW.comp measurable_snd.fst
  have h2 : Measurable fun z : LBel k m Θ Λ => (W z.2.1, z) := h1.prodMk measurable_id
  have t := (off_meas (k := k) (m := m) (Λ := Θ × Λ)).comp h2
  exact t

/-- What a step teaches: `log (1 + φᵀPφ / v)`. -/
noncomputable def lesson (z : LBel k m Θ Λ) (s : S) (a : A) : ℝ := Real.log (1 + width G z (z.2.1, s) a / G.v)

lemma lesson_nonneg (z : LBel k m Θ Λ) (s : S) (a : A) : 0 ≤ lesson G z s a :=
  Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (width_nonneg G z _ a) G.v_pos.le))

lemma lesson_meas : Measurable fun p : LBel k m Θ Λ × (S × A) => lesson G p.1 p.2.1 p.2.2 := by
  have hP : Measurable fun p : LBel k m Θ Λ × (S × A) => p.1.1.1.1 := measurable_subtypeVal.comp measurable_fst.fst.fst
  have hφ : Measurable fun p : LBel k m Θ Λ × (S × A) => G.φ (p.1.2.1, p.2.1) p.2.2 :=
    G.φ_meas.comp ((measurable_fst.snd.fst.prodMk measurable_snd.fst).prodMk measurable_snd.snd)
  exact (((meas_dot hφ (meas_mulVec hP hφ)).div_const _).const_add _).log

variable {G} [Nonempty k] {κ ℓ : ℝ}

/-- KDA on learned features, against a world with any mean outcome. `θ` splits the error between the memory and the misfit, `ω` is what a
misfit is measured against; both only matter in the proof. -/
noncomputable def learnBook (hκ : 0 < κ) (hℓ : 0 < ℓ) (Q : Notes S A (m → ℝ) Λ) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    {W : Θ → m → k → ℝ} (hW : Measurable W) {θ ω : ℝ} (hθ : 0 < θ) (hω : 0 < ω) :
    Book (learnMemo G κ hκ.le Q) (truth G.v G.v_pos μ hμ) κ (κ * slack ℓ) ℓ where
  e z := (1 + θ) * gap W z + ω
  e_pos z := by have := gap_nonneg W z; positivity
  e_meas := ((gap_meas hW).const_mul _).add_const _
  K z s a := (2 * G.v)⁻¹ * ∑ j, (μ s a j - G.φ (z.2.1, s) a ⬝ᵥ mean z j) ^ 2
  stand z s a := cloud_stand G.v_pos (fun F => world_integral G (mean z) (z.2.1, s) a F) (fun F => truth_integral s a F)
  lack z s a := (1 + θ⁻¹) / (2 * G.v) * misfit G μ W z.2.1 s a
  lack_nonneg z s a := mul_nonneg (by have := G.v_pos; positivity) (misfit_nonneg G μ W _ _ _)
  lack_meas := ((misfit_meas (hμ := hμ) G hW).comp (measurable_fst.snd.fst.prodMk measurable_snd)).const_mul _
  cost z s a := by
    have hv := G.v_pos
    set φ := G.φ (z.2.1, s) a with hφ
    have h1 := swapCost_le hv z.1.1.2 φ (W z.2.1) (mean z)
    have h2 : ∑ j, (μ s a j - φ ⬝ᵥ mean z j) ^ 2 ≤ (1 + θ) * ∑ j, (φ ⬝ᵥ (mean z j - W z.2.1 j)) ^ 2 + (1 + θ⁻¹) * misfit G μ W z.2.1 s a := by
      rw [misfit, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun j _ => ?_
      rw [dotProduct_sub, ← hφ]
      set x := φ ⬝ᵥ mean z j
      set w := φ ⬝ᵥ W z.2.1 j
      set b := μ s a j
      have e : (1 + θ) * (x - w) ^ 2 + (1 + θ⁻¹) * (b - w) ^ 2 - (b - x) ^ 2 = θ⁻¹ * (θ * (x - w) + (b - w)) ^ 2 := by field_simp; ring
      have : 0 ≤ θ⁻¹ * (θ * (x - w) + (b - w)) ^ 2 := by positivity
      linarith
    have h3 := mul_le_mul_of_nonneg_left h2 (show 0 ≤ (2 * G.v)⁻¹ by positivity)
    refine h3.trans ?_
    have h4 : (2 * G.v)⁻¹ * ((1 + θ) * ∑ j, (φ ⬝ᵥ (mean z j - W z.2.1 j)) ^ 2) ≤ (1 + θ) * ((2 * G.v)⁻¹ * (φ ⬝ᵥ z.1.1.1 *ᵥ φ * gap W z)) := by
      have := mul_le_mul_of_nonneg_left h1 (show 0 ≤ 1 + θ by positivity)
      refine le_trans (le_of_eq ?_) this
      unfold swapCost; ring
    have w0 : 0 ≤ φ ⬝ᵥ z.1.1.1 *ᵥ φ := form_nonneg z.1.1.2 _
    change _ ≤ ((1 + θ) * gap W z + ω) / κ * (κ / (2 * G.v) * (φ ⬝ᵥ z.1.1.1 *ᵥ φ)) + _
    have e : ((1 + θ) * gap W z + ω) / κ * (κ / (2 * G.v) * (φ ⬝ᵥ z.1.1.1 *ᵥ φ)) =
        (1 + θ) * ((2 * G.v)⁻¹ * (φ ⬝ᵥ z.1.1.1 *ᵥ φ * gap W z)) + ω * ((2 * G.v)⁻¹ * (φ ⬝ᵥ z.1.1.1 *ᵥ φ)) := by field_simp
    rw [e, mul_add]
    have : 0 ≤ ω * ((2 * G.v)⁻¹ * (φ ⬝ᵥ z.1.1.1 *ᵥ φ)) := by positivity
    have e2 : (2 * G.v)⁻¹ * ((1 + θ⁻¹) * misfit G μ W z.2.1 s a) = (1 + θ⁻¹) / (2 * G.v) * misfit G μ W z.2.1 s a := by ring
    linarith
  gain z s a := lesson G z s a
  gain_nonneg z s a := lesson_nonneg G z s a
  gain_meas := lesson_meas G
  Older z z' := z.2.1 = z'.2.1 ∧ z'.1.1.1.det ≤ z.1.1.1.det ∧ ∀ x, (x ⬝ᵥ z.1.1.1 *ᵥ x) * z'.1.1.1.det ≤ z.1.1.1.det * (x ⬝ᵥ z'.1.1.1 *ᵥ x)
  older_refl z := ⟨rfl, le_rfl, fun x => (mul_comm _ _).le⟩
  older_step {z z'} s a y h := by
    have hv := G.v_pos
    have p' := z'.1.1.2
    have d1 := p'.det_pos
    have d2 := (Belief.stepP_posDef (φ := G.φ (z'.2.1, s) a) hv p').det_pos
    have sp := Belief.spread_pos (φ := G.φ (z'.2.1, s) a) hv p'
    have dd := Belief.det_stepP (φ := G.φ (z'.2.1, s) a) hv p'
    have vs : G.v ≤ Belief.spread G.v z'.1.1.1 (G.φ (z'.2.1, s) a) := le_add_of_nonneg_right (form_nonneg p' _)
    have dl : (Belief.stepP G.v (G.φ (z'.2.1, s) a) z'.1.1.1).det ≤ z'.1.1.1.det := by
      refine le_of_mul_le_mul_right ?_ sp
      rw [dd]; exact mul_le_mul_of_nonneg_left vs d1.le
    refine ⟨h.1, dl.trans h.2.1, fun x => ?_⟩
    change (x ⬝ᵥ z.1.1.1 *ᵥ x) * (Belief.stepP G.v (G.φ (z'.2.1, s) a) z'.1.1.1).det ≤
      z.1.1.1.det * (x ⬝ᵥ Belief.stepP G.v (G.φ (z'.2.1, s) a) z'.1.1.1 *ᵥ x)
    have g1 := step_form_ge (φ := G.φ (z'.2.1, s) a) hv p' x
    refine le_of_mul_le_mul_right ?_ d1
    have g2 := mul_le_mul_of_nonneg_right (h.2.2 x) d2.le
    have g3 := mul_le_mul_of_nonneg_left g1 z.1.1.2.det_pos.le
    linarith
  spent z z' := Real.log z.1.1.1.det - Real.log z'.1.1.1.det
  spent_self z := sub_self _
  spent_step {z z'} s a y _ := by
    have := logdet_step (φ := G.φ (z'.2.1, s) a) G.v_pos z'.1.1.2
    change Real.log z.1.1.1.det - Real.log (Belief.stepP G.v (G.φ (z'.2.1, s) a) z'.1.1.1).det = Real.log z.1.1.1.det - Real.log z'.1.1.1.det
      + Real.log (1 + G.φ (z'.2.1, s) a ⬝ᵥ z'.1.1.1 *ᵥ G.φ (z'.2.1, s) a / G.v)
    linarith
  price {z z'} s a h h2 := by
    have h3 := bonus_price G.v_pos hκ.le hℓ z.1.1.2 z'.1.1.2 (G.φ (z'.2.1, s) a) h.2.1 h.2.2 h2
    change κ / (2 * G.v) * (G.φ (z.2.1, s) a ⬝ᵥ z.1.1.1 *ᵥ G.φ (z.2.1, s) a) ≤ _
    rw [h.1]; exact h3

end KDA

section Accounts

attribute [local irreducible] misfit gap lesson trail

variable {S A Θ Λ k m : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] [MeasurableSpace Λ] [Fintype k] [DecidableEq k]
  [Fintype m] [DecidableEq m] [Nonempty k] [Finite A] [Nonempty A]
  {τ : Task S A (m → ℝ)} {H : ℕ} {s0 : S} {C κ ℓ : ℝ} {E : Rounds τ H s0 C} {G : Setup (Θ × S) A k m} {hκ : 0 ≤ κ} {Q : Notes S A (m → ℝ) Λ}
  {μ : S → A → m → ℝ} {hμ : Measurable fun p : S × A => μ p.1 p.2}

/-! ### 6. The accounts of a life

Each is a mean over the agent's own life of `n` steps in the true world, from `x0`. -/

/-- Squared misfit, summed over the steps the agent takes. -/
noncomputable def own (tr : LBel k m Θ Λ → LBel k m Θ Λ) (c : Claims τ (learnMemo G κ hκ Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    (W : Θ → m → k → ℝ) (n : ℕ) (x0 : Full S (LBel k m Θ Λ)) : ℝ≥0∞ :=
  walk tr c (truth G.v G.v_pos μ hμ) (fun x => ENNReal.ofReal (misfit G μ W x.2.2.1.2.1 x.1 (c.play x))) n x0

/-- Squared misfit, summed over the steps the plan `g` would take in the true world, once per episode, for the network in use in that episode. -/
noncomputable def plan (tr : LBel k m Θ Λ → LBel k m Θ Λ) (c : Claims τ (learnMemo G κ hκ Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    (W : Θ → m → k → ℝ) (g : ℕ → S → A) (n : ℕ) (x0 : Full S (LBel k m Θ Λ)) : ℝ≥0∞ :=
  walk tr c (truth G.v G.v_pos μ hμ) (dawn H fun z => trail τ (truth G.v G.v_pos μ hμ) g (misfit G μ W z.2.1) H s0) n x0

/-- What the life teaches: `log (1 + φᵀPφ / v)` with the live memory, summed over all steps. -/
noncomputable def taught (tr : LBel k m Θ Λ → LBel k m Θ Λ) (c : Claims τ (learnMemo G κ hκ Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    (n : ℕ) (x0 : Full S (LBel k m Θ Λ)) : ℝ≥0∞ :=
  walk tr c (truth G.v G.v_pos μ hμ) (fun x => ENNReal.ofReal (lesson G x.2.1 x.1 (c.play x))) n x0

/-- Squared distance of the memory from the readout `W ϑ`, summed over episode starts. -/
noncomputable def errs (tr : LBel k m Θ Λ → LBel k m Θ Λ) (c : Claims τ (learnMemo G κ hκ Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    (W : Θ → m → k → ℝ) (n : ℕ) (x0 : Full S (LBel k m Θ Λ)) : ℝ≥0∞ :=
  walk tr c (truth G.v G.v_pos μ hμ) (dawn H fun z => ENNReal.ofReal (gap W z)) n x0

/-- What the critic gets wrong: twice its overclaims at the agent's own steps, plus, once per episode, how far it falls short of its targets on
the path of `g` through the world its memory predicts. -/
noncomputable def slips (tr : LBel k m Θ Λ → LBel k m Θ Λ) (c : Claims τ (learnMemo G κ hκ Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    (g : ℕ → S → A) (n : ℕ) (x0 : Full S (LBel k m Θ Λ)) : ℝ≥0∞ :=
  walk tr c (truth G.v G.v_pos μ hμ) (fun x => ENNReal.ofReal (2 * c.over x.2.2.1 (x.2.2.2 - 1) x.1)) n x0
    + walk tr c (truth G.v G.v_pos μ hμ) (dawn H fun z => ENNReal.ofReal (c.short g z H s0)) n x0

lemma own_meas (c : Claims τ (learnMemo G κ hκ Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2) {W : Θ → m → k → ℝ} (hW : Measurable W) :
    Measurable fun x : Full S (LBel k m Θ Λ) => ENNReal.ofReal (misfit G μ W x.2.2.1.2.1 x.1 (c.play x)) := by
  have p : Measurable fun x : Full S (LBel k m Θ Λ) => (x.2.2.1.2.1, (x.1, c.play x)) :=
    measurable_snd.snd.fst.snd.fst.prodMk (measurable_fst.prodMk (play_meas c))
  exact ((misfit_meas (hμ := hμ) G hW).comp p).ennreal_ofReal

lemma taught_meas (c : Claims τ (learnMemo G κ hκ Q) E) :
    Measurable fun x : Full S (LBel k m Θ Λ) => ENNReal.ofReal (lesson G x.2.1 x.1 (c.play x)) := by
  have p : Measurable fun x : Full S (LBel k m Θ Λ) => (x.2.1, (x.1, c.play x)) := measurable_snd.fst.prodMk (measurable_fst.prodMk (play_meas c))
  exact ((lesson_meas G).comp p).ennreal_ofReal

lemma plan_meas (hμ : Measurable fun p : S × A => μ p.1 p.2) {W : Θ → m → k → ℝ} (hW : Measurable W) {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) :
    Measurable fun z : LBel k m Θ Λ => trail τ (truth G.v G.v_pos μ hμ) g (misfit G μ W z.2.1) H s0 := by
  have p1 : Measurable fun p : LBel k m Θ Λ × (S × A) => p.1.2.1 := measurable_fst.snd.fst
  have p2 : Measurable fun p : LBel k m Θ Λ × (S × A) => (p.1.2.1, p.2) := p1.prodMk measurable_snd
  have m0 : Measurable fun p : LBel k m Θ Λ × (S × A) => misfit G μ W p.1.2.1 p.2.1 p.2.2 := (misfit_meas (hμ := hμ) G hW).comp p2
  have m1 := trail_meas (τ := τ) (T := truth G.v G.v_pos μ hμ) (f := fun z : LBel k m Θ Λ => misfit G μ W z.2.1) hg m0 H
  have m2 : Measurable fun z : LBel k m Θ Λ => (z, s0) := measurable_id.prodMk measurable_const
  exact m1.comp m2

/-! ### 7. The loss of KDA on learned features -/

set_option maxHeartbeats 1000000 in
/-- **The loss on learned features**, for any critic, any trainer `tr` that rewrites network and memory between episodes, any readouts `W` to
compare with, any plan `g`, and any `θ, ω > 0`. The misfit enters only on the agent's own path and on the path of `g`. -/
theorem learned_loss (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hcap : ∀ h, Measurable (E.cap h))
    {tr : LBel k m Θ Λ → LBel k m Θ Λ} (htr : Measurable tr) (c : Claims τ (learnMemo G κ hκ.le Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    {W : Θ → m → k → ℝ} (hW : Measurable W) {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) {θ ω : ℝ} (hθ : 0 < θ) (hω : 0 < ω)
    (z0 : LBel k m Θ Λ) (N : ℕ) :
    ENNReal.ofReal (N * worth τ (truth G.v G.v_pos μ hμ) g H s0) ≤
      ENNReal.ofReal ((real τ (truth G.v G.v_pos μ hμ)).ret s0 (agent c htr (s0, z0, z0, H)) Prod.fst 1 (N * H))
      + ENNReal.ofReal (C ^ 2 / (6 * κ)) * (ENNReal.ofReal (1 + θ) * errs tr c hμ W (N * H) (s0, z0, z0, H) + N * ENNReal.ofReal ω)
      + ENNReal.ofReal (18 * (κ * slack ℓ) + C / ℓ) * taught tr c hμ (N * H) (s0, z0, z0, H)
      + ENNReal.ofReal (8 * κ * (1 + θ⁻¹) / (ω * G.v)) * (own tr c hμ W (N * H) (s0, z0, z0, H) + plan tr c hμ W g (N * H) (s0, z0, z0, H))
      + slips tr c hμ g (N * H) (s0, z0, z0, H) := by
  set T := truth G.v G.v_pos μ hμ with hT
  set x0 : Full S (LBel k m Θ Λ) := (s0, z0, z0, H)
  set r := 8 * κ * (1 + θ⁻¹) / (ω * G.v) with hr
  have hv := G.v_pos
  have r0 : 0 ≤ r := by positivity
  let B := learnBook (G := G) hκ hℓ Q hμ hW hθ hω
  have Be : ∀ z, B.e z = (1 + θ) * gap W z + ω := fun _ => rfl
  have Bl : ∀ z s a, B.lack z s a = (1 + θ⁻¹) / (2 * G.v) * misfit G μ W z.2.1 s a := fun _ _ _ => rfl
  have eω : ∀ z, ω ≤ B.e z := fun z => by
    rw [Be]; have := mul_nonneg (show 0 ≤ 1 + θ by positivity) (gap_nonneg W z); linarith
  have cheap : ∀ z s a, 16 * κ / B.e z * B.lack z s a ≤ r * misfit G μ W z.2.1 s a := fun z s a => by
    have l0 := B.lack_nonneg z s a
    have h1 : 16 * κ / B.e z ≤ 16 * κ / ω := div_le_div_of_nonneg_left (by positivity) hω (eω z)
    refine (mul_le_mul_of_nonneg_right h1 l0).trans (le_of_eq ?_)
    rw [Bl, hr]; field_simp; ring
  let q : LBel k m Θ Λ → ℕ → S → ℝ := fun z h s => min C (16 * κ / B.e z * B.lack z s (g h s))
  have q0 : ∀ z h s, 0 ≤ q z h s := fun z h s =>
    le_min hC.le (mul_nonneg (div_nonneg (by positivity) (B.e_pos z).le) (B.lack_nonneg z s _))
  have qC : ∀ z h s, q z h s ≤ C := fun _ _ _ => min_le_left _ _
  have qm : ∀ h, Measurable fun p : LBel k m Θ Λ × S => q p.1 h p.2 := fun h => by
    have p1 : Measurable fun p : LBel k m Θ Λ × S => (p.1, (p.2, g h p.2)) := measurable_fst.prodMk (measurable_snd.prodMk ((hg h).comp measurable_snd))
    exact measurable_const.min (((B.e_meas.comp measurable_fst).const_div _).mul (B.lack_meas.comp p1))
  have qm' : ∀ z h, Measurable (q z h) := fun z h => (qm h).comp (f := fun s => (z, s)) (measurable_const.prodMk measurable_id)
  let tl : LBel k m Θ Λ → ℝ := fun z => toll τ T g (q z) H s0
  have tom : Measurable tl := (toll_meas (τ := τ) (T := T) hg qm H).comp (f := fun z => (z, s0)) (measurable_id.prodMk measurable_const)
  have to0 : ∀ z, 0 ≤ tl z := fun z => ((toll_mem (τ := τ) (T := T) hg (qm' z) (q0 z) (qC z) H).2 s0).1
  have sm := short_mem hg c hC.le hcap H
  let sho : LBel k m Θ Λ → ℝ := fun z => c.short g z H s0
  have shm : Measurable sho := sm.1.comp (f := fun z => (z, s0)) (measurable_id.prodMk measurable_const)
  have sh0 : ∀ z, 0 ≤ sho z := fun z => (sm.2 z s0).1
  have wC : worth τ T g H s0 ≤ C := (worth_le_cap (T := T) hg E H s0 E.start).trans (E.cap_le E.start)
  have hopt : ∀ z, B.e z / (6 * κ) * C ≤ 1 → worth τ T g H s0 ≤ c.V z H s0 + (sho z + tl z) + B.e z / κ * (C ^ 2 / 8) := fun z hz => by
    have ez := B.e_pos z
    refine optimism_path (T := T) hg (qm' z) (q0 z) (qC z) c hC hcap (K := B.K z) (x := B.lack z) (div_pos ez hκ) ?_ (B.stand z) (B.lack_nonneg z)
      (B.cost z) fun h s => le_of_eq ?_
    · have : B.e z / (6 * κ) * C = (B.e z / κ * C) / 6 := by field_simp
      rw [this] at hz; linarith
    · change min C (16 / (B.e z / κ) * _) = min C (16 * κ / B.e z * _)
      congr 2; field_simp
  have h := bill (T := T) c htr B (shm.add tom) (fun z => add_nonneg (sh0 z) (to0 z)) hC hκ (mul_nonneg hκ.le (slack_pos hℓ).le) hℓ hH wC hopt z0 N
  refine h.trans ?_
  have mo := own_meas c hμ hW
  have mp := plan_meas (G := G) (Λ := Λ) (H := H) (s0 := s0) (τ := τ) hμ hW hg
  -- misfit under the agent
  have b1 : walk tr c T (fun x => ENNReal.ofReal (16 * κ / B.e x.2.2.1 * B.lack x.2.2.1 x.1 (c.play x))) (N * H) x0 ≤
      ENNReal.ofReal r * own tr c hμ W (N * H) x0 := by
    rw [own, ← walk_mul htr c T mo]
    refine walk_mono c T (fun x => ?_) _ _
    rw [← ENNReal.ofReal_mul r0]
    exact ENNReal.ofReal_le_ofReal (cheap _ _ _)
  -- misfit under the plan
  have b2 : walk tr c T (dawn H fun z => ENNReal.ofReal (sho z + tl z)) (N * H) x0 ≤
      walk tr c T (dawn H fun z => ENNReal.ofReal (c.short g z H s0)) (N * H) x0 + ENNReal.ofReal r * plan tr c hμ W g (N * H) x0 := by
    rw [plan, ← walk_mul htr c T (dawn_meas mp H), ← walk_add htr c T (dawn_meas shm.ennreal_ofReal H) ((dawn_meas mp H).const_mul _)]
    refine walk_mono c T (fun x => ?_) _ _
    unfold dawn
    split_ifs with hx
    · dsimp only
      rw [ENNReal.ofReal_add (sh0 _) (to0 _)]
      refine add_le_add le_rfl ?_
      have mf : Measurable fun p : S × A => misfit G μ W x.2.1.2.1 p.1 p.2 :=
        (misfit_meas (hμ := hμ) G hW).comp (f := fun p : S × A => (x.2.1.2.1, p)) (measurable_const.prodMk measurable_id)
      exact toll_le (τ := τ) (T := T) hg r0 (qm' _) (q0 _) (qC _) mf (fun h s => (min_le_right _ _).trans (cheap _ _ _)) H s0
    · simp
  -- the error of the memory
  have b3 : walk tr c T (dawn H fun z => ENNReal.ofReal (B.e z)) (N * H) x0 = ENNReal.ofReal (1 + θ) * errs tr c hμ W (N * H) x0 + N * ENNReal.ofReal ω := by
    have mg : Measurable fun z : LBel k m Θ Λ => ENNReal.ofReal (gap W z) := (gap_meas hW).ennreal_ofReal
    have e : (dawn (S := S) H fun z : LBel k m Θ Λ => ENNReal.ofReal (B.e z)) = fun x => ENNReal.ofReal (1 + θ) * dawn H (fun z => ENNReal.ofReal (gap W z)) x
        + dawn H (fun _ => ENNReal.ofReal ω) x := by
      funext x; unfold dawn
      split_ifs
      · dsimp only
        rw [Be, ENNReal.ofReal_add (mul_nonneg (by positivity) (gap_nonneg _ _)) hω.le, ENNReal.ofReal_mul (by positivity)]
      · simp
    rw [e, walk_add htr c T ((dawn_meas mg H).const_mul _) (dawn_meas measurable_const H), walk_mul htr c T (dawn_meas mg H), errs]
    congr 1
    rw [walk_dawn c htr hH measurable_const rfl]
    simp
  rw [b3]
  have t := add_le_add (add_le_add (add_le_add (add_le_add (add_le_add (le_refl (ENNReal.ofReal ((real τ T).ret s0 (agent c htr x0) Prod.fst 1 (N * H))))
    (le_refl (walk tr c T (fun x => ENNReal.ofReal (2 * c.over x.2.2.1 (x.2.2.2 - 1) x.1)) (N * H) x0))) b1)
    (le_refl (ENNReal.ofReal (18 * (κ * slack ℓ) + C / ℓ) * taught tr c hμ (N * H) x0)))
    (le_refl (ENNReal.ofReal (C ^ 2 / (6 * κ)) * (ENNReal.ofReal (1 + θ) * errs tr c hμ W (N * H) x0 + N * ENNReal.ofReal ω)))) b2
  refine t.trans (le_of_eq ?_)
  unfold slips; ring

/-- What a free price `ω` is worth. -/
lemma trade {a b x y : ℝ} (ha : 0 < a) (hb : 0 ≤ b) (h : ∀ ω, 0 < ω → x ≤ y + a * ω + b / ω) : x ≤ y + 2 * √(a * b) := by
  rcases hb.eq_or_lt with rfl | hb
  · refine le_of_forall_pos_le_add fun δ hδ => ?_
    have := h (δ / a) (by positivity)
    have e : a * (δ / a) = δ := by field_simp
    rw [e] at this; simpa using this
  · have h1 := h (√(a * b) / a) (by positivity)
    have q : √(a * b) ^ 2 = a * b := Real.sq_sqrt (by positivity)
    have q0 : 0 < √(a * b) := by positivity
    have e1 : a * (√(a * b) / a) = √(a * b) := by field_simp
    have e2 : b / (√(a * b) / a) = √(a * b) := by
      rw [div_div_eq_mul_div, div_eq_iff q0.ne']; nlinarith
    rw [e1, e2] at h1; linarith

/-- **The same loss in real numbers**, with the best `ω`. `A` bounds the memory's error at the episode starts, `I` what the life teaches, `D` the
squared misfit on the agent's path and on the path of `g` together, `X` what the critic gets wrong. -/
theorem learned_loss_real (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hcap : ∀ h, Measurable (E.cap h))
    {tr : LBel k m Θ Λ → LBel k m Θ Λ} (htr : Measurable tr) (c : Claims τ (learnMemo G κ hκ.le Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    {W : Θ → m → k → ℝ} (hW : Measurable W) {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) {θ : ℝ} (hθ : 0 < θ)
    (z0 : LBel k m Θ Λ) {N : ℕ} (hN : 0 < N) {A' I D X : ℝ} (A0 : 0 ≤ A') (I0 : 0 ≤ I) (D0 : 0 ≤ D) (X0 : 0 ≤ X)
    (hA : errs tr c hμ W (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal A') (hI : taught tr c hμ (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal I)
    (hD : own tr c hμ W (N * H) (s0, z0, z0, H) + plan tr c hμ W g (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal D)
    (hX : slips tr c hμ g (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal X) :
    N * worth τ (truth G.v G.v_pos μ hμ) g H s0 -
        (real τ (truth G.v G.v_pos μ hμ)).ret s0 (agent c htr (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * ((1 + θ) * A') + (18 * (κ * slack ℓ) + C / ℓ) * I + C * √(16 / 3 * (1 + θ⁻¹) * (N * D / G.v)) + X := by
  have hv := G.v_pos
  have sl := slack_pos hℓ
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have R0 := (ret_eq (T := truth G.v G.v_pos μ hμ) htr c (s0, z0, z0, H) (N * H)).1
  set R := (real τ (truth G.v G.v_pos μ hμ)).ret s0 (agent c htr (s0, z0, z0, H)) Prod.fst 1 (N * H)
  have key : ∀ ω, 0 < ω → N * worth τ (truth G.v G.v_pos μ hμ) g H s0 ≤
      (R + C ^ 2 / (6 * κ) * ((1 + θ) * A') + (18 * (κ * slack ℓ) + C / ℓ) * I + X) + C ^ 2 / (6 * κ) * N * ω
        + 8 * κ * (1 + θ⁻¹) / G.v * D / ω := fun ω hω => by
    have h := learned_loss hκ hℓ hC hH hcap htr c hμ hW hg hθ hω z0 N
    have h2 : ENNReal.ofReal (N * worth τ (truth G.v G.v_pos μ hμ) g H s0) ≤
        ENNReal.ofReal R + ENNReal.ofReal (C ^ 2 / (6 * κ)) * (ENNReal.ofReal (1 + θ) * ENNReal.ofReal A' + ENNReal.ofReal N * ENNReal.ofReal ω)
        + ENNReal.ofReal (18 * (κ * slack ℓ) + C / ℓ) * ENNReal.ofReal I
        + ENNReal.ofReal (8 * κ * (1 + θ⁻¹) / (ω * G.v)) * ENNReal.ofReal D + ENNReal.ofReal X := by
      refine h.trans ?_
      rw [← ENNReal.ofReal_natCast]
      gcongr
    rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity),
      ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity),
      ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity),
      ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity),
      ENNReal.ofReal_le_ofReal_iff (by positivity)] at h2
    refine h2.trans (le_of_eq ?_)
    field_simp; ring
  have t := trade (by positivity) (by positivity) key
  have e : 2 * √(C ^ 2 / (6 * κ) * N * (8 * κ * (1 + θ⁻¹) / G.v * D)) = C * √(16 / 3 * (1 + θ⁻¹) * (N * D / G.v)) := by
    rw [← Real.sqrt_sq hC.le, ← Real.sqrt_mul (sq_nonneg C), show (2 : ℝ) = √(2 ^ 2) by rw [Real.sqrt_sq (by norm_num)], ← Real.sqrt_mul (by positivity),
      Real.sqrt_sq hC.le]
    congr 1; field_simp; ring
  rw [e] at t; linarith

end Accounts

/-! ### 8. What builds up over a life in which a trainer steps in -/

section Drift

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]
  {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C : ℝ} {E : Rounds τ H s0 C}

/-- `r` of the memory that a trainer is handed, in the mean, at the last step of each episode; nothing at other steps. -/
noncomputable def dusk (c : Claims τ M E) (T : Kernel (S × A) Y) (r : Z → ℝ≥0∞) (x : Full S Z) : ℝ≥0∞ :=
  if x.2.2.2 ≤ 1 then ∫⁻ y, r (M.upd x.2.1 x.1 (c.play x) y) ∂(T (x.1, c.play x)) else 0

variable (c : Claims τ M E) (T : Kernel (S × A) Y) [IsMarkovKernel T] {tr : Z → Z} (htr : Measurable tr)

lemma upd_meas' (z : Z) (s : S) (a : A) : Measurable (M.upd z s a) :=
  M.upd_meas.comp (f := fun y => ((z, (s, a)), y)) (measurable_const.prodMk measurable_id)

lemma dusk_meas {r : Z → ℝ≥0∞} (hr : Measurable r) : Measurable (dusk c T r) := by
  have hp : Measurable fun q : Full S Z × Y => c.play q.1 := (play_meas c).comp measurable_fst
  have h1 : Measurable fun q : Full S Z × Y => ((q.1.2.1, (q.1.1, c.play q.1)), q.2) :=
    (measurable_fst.snd.fst.prodMk (measurable_fst.fst.prodMk hp)).prodMk measurable_snd
  have h2 : Measurable fun q : Full S Z × Y => r (M.upd q.1.2.1 q.1.1 (c.play q.1) q.2) := hr.comp (M.upd_meas.comp h1)
  have hc : Measurable fun x : Full S Z => x.2.2.2 := measurable_snd.snd.snd
  exact Measurable.ite (hc measurableSet_Iic)
    (h2.lintegral_kernel_prod_right' (κ := T.comap (fun x : Full S Z => (x.1, c.play x)) (measurable_fst.prodMk (play_meas c)))) measurable_const

lemma next_clock' (x : Full S Z) (a : A) (y : Y) : (next τ M tr H x a y).2.2.2 = if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1 := by
  unfold next; split_ifs <;> rfl

lemma next_live' (x : Full S Z) (a : A) (y : Y) :
    (next τ M tr H x a y).2.1 = if x.2.2.2 ≤ 1 then tr (M.upd x.2.1 x.1 a y) else M.upd x.2.1 x.1 a y := by
  unfold next; split_ifs <;> rfl

include htr in
/-- **A quantity that writes raise by `w` and the trainer by `r`**, summed over episode starts: at every start it is at most what it was at first
plus all that was added, in the mean. -/
lemma drift_sum {f r : Z → ℝ≥0∞} (hf : Measurable f) (hr : Measurable r) {w : Full S Z → ℝ≥0∞} (hw : Measurable w)
    (h1 : ∀ x : Full S Z, ∫⁻ y, f (M.upd x.2.1 x.1 (c.play x) y) ∂(T (x.1, c.play x)) ≤ f x.2.1 + w x) (h2 : ∀ z, f (tr z) ≤ f z + r z) :
    ∀ n x, walk tr c T (dawn H f) n x ≤ starts H n x.2.2.2 * (f x.2.1 + walk tr c T (fun x => w x + dusk c T r x) n x)
  | 0, x => by simp [walk]
  | n + 1, x => by
    have mt : Measurable fun x => w x + dusk c T r x := hw.add (dusk_meas c T hr)
    have mn := next_meas' (τ := τ) (M := M) (tr := tr) htr (H := H) x (c.play x)
    have ml : Measurable fun y => f (next τ M tr H x (c.play x) y).2.1 := hf.comp mn.snd.fst
    have mu : Measurable fun y => f (M.upd x.2.1 x.1 (c.play x) y) := hf.comp (upd_meas' _ _ _)
    have mw : Measurable fun y => walk tr c T (fun x => w x + dusk c T r x) n (next τ M tr H x (c.play x) y) := (walk_meas htr c T mt n).comp mn
    have one : ∫⁻ y, f (next τ M tr H x (c.play x) y).2.1 ∂(T (x.1, c.play x)) ≤ f x.2.1 + (w x + dusk c T r x) := by
      simp only [next_live']
      unfold dusk
      split_ifs with hx
      · refine (lintegral_mono fun y => h2 _).trans ?_
        rw [lintegral_add_left mu, ← add_assoc]
        exact add_le_add (h1 x) le_rfl
      · rw [add_zero]; exact h1 x
    have two : ∫⁻ y, walk tr c T (dawn H f) n (next τ M tr H x (c.play x) y) ∂(T (x.1, c.play x)) ≤
        starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) * (f x.2.1 + walk tr c T (fun x => w x + dusk c T r x) (n + 1) x) := by
      refine (lintegral_mono fun y => drift_sum hf hr hw h1 h2 n _).trans ?_
      simp only [next_clock']
      have ms : Measurable fun y => f (next τ M tr H x (c.play x) y).2.1 + walk tr c T (fun x => w x + dusk c T r x) n (next τ M tr H x (c.play x) y) :=
        ml.add mw
      rw [lintegral_const_mul _ ms, lintegral_add_left ml]
      refine mul_le_mul_right ((add_le_add one le_rfl).trans (le_of_eq ?_)) _
      rw [walk]; ring
    have e : ((starts H (n + 1) x.2.2.2 : ℕ) : ℝ≥0∞) = (if x.2.2.2 = H then 1 else 0) + starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) := by
      rw [starts]; push_cast; split_ifs <;> rfl
    rw [e, add_mul]
    refine add_le_add ?_ two
    unfold dawn
    split_ifs
    · rw [one_mul]; exact le_self_add
    · simp

include htr in
/-- **What a life can spend**: the stock `f` it starts with and what the trainer puts back. `ok n z` is any property that writes and the trainer
keep, with `n` steps left. -/
lemma spend_sum {f r : Z → ℝ≥0∞} (hf : Measurable f) (hr : Measurable r) {w : Full S Z → ℝ≥0∞} {ok : ℕ → Z → Prop}
    (k1 : ∀ n z s a y, ok (n + 1) z → ok n (M.upd z s a y)) (k2 : ∀ n z, ok n z → ok n (tr z))
    (h1 : ∀ n (x : Full S Z), ok (n + 1) x.2.1 → w x + ∫⁻ y, f (M.upd x.2.1 x.1 (c.play x) y) ∂(T (x.1, c.play x)) ≤ f x.2.1)
    (h2 : ∀ n z, ok n z → f (tr z) ≤ f z + r z) :
    ∀ n x, ok n x.2.1 → walk tr c T w n x ≤ f x.2.1 + walk tr c T (dusk c T r) n x
  | 0, x, _ => by simp [walk]
  | n + 1, x, hx => by
    have mn := next_meas' (τ := τ) (M := M) (tr := tr) htr (H := H) x (c.play x)
    have ml : Measurable fun y => f (next τ M tr H x (c.play x) y).2.1 := hf.comp mn.snd.fst
    have mu : Measurable fun y => f (M.upd x.2.1 x.1 (c.play x) y) := hf.comp (upd_meas' _ _ _)
    have on : ∀ y, ok n (next τ M tr H x (c.play x) y).2.1 := fun y => by
      rw [next_live']; split_ifs
      · exact k2 _ _ (k1 _ _ _ _ _ hx)
      · exact k1 _ _ _ _ _ hx
    have one : ∫⁻ y, f (next τ M tr H x (c.play x) y).2.1 ∂(T (x.1, c.play x)) ≤
        ∫⁻ y, f (M.upd x.2.1 x.1 (c.play x) y) ∂(T (x.1, c.play x)) + dusk c T r x := by
      simp only [next_live']
      unfold dusk
      split_ifs
      · rw [← lintegral_add_left mu]
        exact lintegral_mono fun y => h2 n _ (k1 _ _ _ _ _ hx)
      · rw [add_zero]
    have ih := lintegral_mono (μ := T (x.1, c.play x)) fun y => spend_sum hf hr k1 k2 h1 h2 n _ (on y)
    rw [lintegral_add_left ml] at ih
    rw [walk, walk]
    calc _ ≤ w x + (∫⁻ y, f (M.upd x.2.1 x.1 (c.play x) y) ∂(T (x.1, c.play x)) + dusk c T r x
          + ∫⁻ y, walk tr c T (dusk c T r) n (next τ M tr H x (c.play x) y) ∂(T (x.1, c.play x))) :=
          add_le_add le_rfl (ih.trans (add_le_add one le_rfl))
      _ = (w x + ∫⁻ y, f (M.upd x.2.1 x.1 (c.play x) y) ∂(T (x.1, c.play x))) + (dusk c T r x
          + ∫⁻ y, walk tr c T (dusk c T r) n (next τ M tr H x (c.play x) y) ∂(T (x.1, c.play x))) := by ring
      _ ≤ _ := add_le_add (h1 n x hx) le_rfl

end Drift

/-! ### 9. One write, when the features do not fit -/

section Write

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] {P : Matrix k k ℝ} {v : ℝ} {φ : k → ℝ}

omit [Fintype k] [DecidableEq k] in
lemma cloud_moments (hv : 0 < v) (b : m → ℝ) (j : m) : (Integrable (cloud v b) ∧ ∫ y, cloud v b y = 1) ∧
    (Integrable (fun y : m → ℝ => y j * cloud v b y) ∧ ∫ y : m → ℝ, y j * cloud v b y = b j) ∧
    Integrable (fun y : m → ℝ => (y j - b j) ^ 2 * cloud v b y) ∧ ∫ y : m → ℝ, (y j - b j) ^ 2 * cloud v b y = v := by
  have e : Belief.lik v b (fun j : m => Pi.single j (1 : ℝ)) = cloud v b := by
    funext y; rw [lik_cloud]; simp
  have h0 := Belief.lik_integral (φ := b) hv (fun j : m => Pi.single j (1 : ℝ))
  have h1 := lik_mean (φ := b) hv (fun j : m => Pi.single j (1 : ℝ)) j
  have h2 := noise_second (φ := b) hv (fun j : m => Pi.single j (1 : ℝ)) j
  simp only [e, dotProduct_single, mul_one] at h0 h1 h2
  exact ⟨h0, h1, h2⟩

/-- Writing an outcome `t`, with `u` the memory's error at `φ` and `c` what the readout `w` predicts: the new distance to `w`. -/
lemma energy_step (hv : 0 < v) (hP : P.PosDef) (S : Matrix k m ℝ) (w : k → ℝ) (j : m) (y : m → ℝ) :
    Belief.energy (Belief.stepP v φ P) (fun i => Belief.stepS v φ y P S i j) w =
      Belief.energy P (fun i => S i j) w + (y j - φ ⬝ᵥ w) ^ 2 / v - (y j - φ ⬝ᵥ fun i => S i j) ^ 2 / Belief.spread v P φ := by
  have h := Belief.bayes_step (φ := φ) hv hP (fun i => S i j) w (y j)
  rw [stepS_col]
  rw [div_eq_inv_mul, div_eq_inv_mul]; linear_combination -h

/-- One write, one output, true mean `b`: the distance to `w` rises by at most the lesson and the squared misfit over `v`, in the mean. -/
lemma energy_miss (hv : 0 < v) (hP : P.PosDef) (S : Matrix k m ℝ) (w : k → ℝ) (b : m → ℝ) (j : m) :
    Integrable (fun y : m → ℝ => Belief.energy (Belief.stepP v φ P) (fun i => Belief.stepS v φ y P S i j) w * cloud v b y) ∧
    ∫ y : m → ℝ, Belief.energy (Belief.stepP v φ P) (fun i => Belief.stepS v φ y P S i j) w * cloud v b y ≤
      Belief.energy P (fun i => S i j) w + Real.log (1 + φ ⬝ᵥ P *ᵥ φ / v) + (b j - φ ⬝ᵥ w) ^ 2 / v := by
  set μ : k → ℝ := fun i => S i j
  set c := φ ⬝ᵥ w
  set u := φ ⬝ᵥ μ
  set s := Belief.spread v P φ
  have sp : 0 < s := Belief.spread_pos hv hP
  set β := v⁻¹ - s⁻¹
  set ζ := 2 * v⁻¹ * (b j - c) - 2 * s⁻¹ * (b j - u)
  set α := Belief.energy P μ w + v⁻¹ * (b j - c) ^ 2 - s⁻¹ * (b j - u) ^ 2
  have e : ∀ y : m → ℝ, Belief.energy (Belief.stepP v φ P) (fun i => Belief.stepS v φ y P S i j) w * cloud v b y =
      (α - ζ * b j) * cloud v b y + ζ * (y j * cloud v b y) + β * ((y j - b j) ^ 2 * cloud v b y) := fun y => by
    rw [energy_step hv hP]; simp only [α, β, ζ]; ring
  obtain ⟨h0, h1, h2⟩ := cloud_moments hv b j
  have i1 := h0.1.const_mul (α - ζ * b j)
  have i2 := h1.1.const_mul ζ
  have i3 := h2.1.const_mul β
  have i12 : Integrable (fun y => (α - ζ * b j) * cloud v b y + ζ * (y j * cloud v b y)) := i1.add i2
  simp only [e]
  refine ⟨i12.add i3, ?_⟩
  rw [integral_add i12 i3, integral_add i1 i2, integral_const_mul, integral_const_mul, integral_const_mul, h0.2, h1.2, h2.2]
  have hf := form_nonneg hP φ
  have e1 : (1 + φ ⬝ᵥ P *ᵥ φ / v) = s / v := by simp only [s, Belief.spread]; field_simp
  have g1 : β * v ≤ Real.log (1 + φ ⬝ᵥ P *ᵥ φ / v) := by
    have := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + φ ⬝ᵥ P *ᵥ φ / v by positivity)
    refine le_trans (le_of_eq ?_) this
    rw [e1]; simp only [β]; field_simp
  have g2 : 0 ≤ s⁻¹ * (b j - u) ^ 2 := by positivity
  have g3 : (b j - c) ^ 2 / v = v⁻¹ * (b j - c) ^ 2 := by rw [div_eq_inv_mul]
  rw [g3]; simp only [α]; linarith

end Write

section KDAWrite

variable {S A Θ Λ k m : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] [MeasurableSpace Λ] [Fintype k] [DecidableEq k]
  [Fintype m] [DecidableEq m] [Nonempty k] {G : Setup (Θ × S) A k m} {κ : ℝ} {hκ : 0 ≤ κ} {Q : Notes S A (m → ℝ) Λ}
  {μ : S → A → m → ℝ} {hμ : Measurable fun p : S × A => μ p.1 p.2}

lemma gap_eq (W : Θ → m → k → ℝ) (z : LBel k m Θ Λ) : gap W z = ∑ j, Belief.energy z.1.1.1 (fun i => z.1.2 i j) (W z.2.1 j) :=
  Finset.sum_congr rfl fun j _ => energy_symm _ _ _

/-- One write raises the memory's distance from `W ϑ` by at most `m` times the lesson plus the squared misfit over `v`, in the mean. -/
lemma gap_write {W : Θ → m → k → ℝ} (z : LBel k m Θ Λ) (s : S) (a : A) :
    ∫⁻ y, ENNReal.ofReal (gap W ((learnMemo G κ hκ Q).upd z s a y)) ∂(truth G.v G.v_pos μ hμ (s, a)) ≤
      ENNReal.ofReal (gap W z + Fintype.card m * lesson G z s a + misfit G μ W z.2.1 s a / G.v) := by
  have hv := G.v_pos
  set φ := G.φ (z.2.1, s) a with hφ
  have h := fun j => energy_miss (φ := φ) hv z.1.1.2 z.1.2 (W z.2.1 j) (μ s a) j
  have e2 : ∀ y, gap W ((learnMemo G κ hκ Q).upd z s a y) * cloud G.v (μ s a) y =
      ∑ j, Belief.energy (Belief.stepP G.v φ z.1.1.1) (fun i => Belief.stepS G.v φ y z.1.1.1 z.1.2 i j) (W z.2.1 j)
        * cloud G.v (μ s a) y := fun y => by rw [gap_eq, Finset.sum_mul]; rfl
  have c0 : ∀ y, 0 ≤ cloud G.v (μ s a) y := fun y => Finset.prod_nonneg fun j _ => by unfold Belief.normal; positivity
  have hi : Integrable fun y => gap W ((learnMemo G κ hκ Q).upd z s a y) * cloud G.v (μ s a) y := by
    simp only [e2]; exact integrable_finsetSum _ fun j _ => (h j).1
  have mg : Measurable fun y => gap W ((learnMemo G κ hκ Q).upd z s a y) := by
    have e : ∀ y, gap W ((learnMemo G κ hκ Q).upd z s a y) = ∑ j, (Belief.energy z.1.1.1 (fun i => z.1.2 i j) (W z.2.1 j)
        + (y j - φ ⬝ᵥ W z.2.1 j) ^ 2 / G.v - (y j - φ ⬝ᵥ fun i => z.1.2 i j) ^ 2 / Belief.spread G.v z.1.1.1 φ) := fun y => by
      rw [gap_eq]; exact Finset.sum_congr rfl fun j _ => energy_step hv z.1.1.2 _ _ _ _
    simp only [e]
    fun_prop
  rw [truth_lintegral s a mg.ennreal_ofReal]
  have e3 : ∀ y, ENNReal.ofReal (cloud G.v (μ s a) y) * ENNReal.ofReal (gap W ((learnMemo G κ hκ Q).upd z s a y)) =
      ENNReal.ofReal (gap W ((learnMemo G κ hκ Q).upd z s a y) * cloud G.v (μ s a) y) := fun y => by
    rw [← ENNReal.ofReal_mul (c0 y), mul_comm]
  simp only [e3]
  rw [← ofReal_integral_eq_lintegral_ofReal hi (Filter.Eventually.of_forall fun y => mul_nonneg (gap_nonneg _ _) (c0 y))]
  refine ENNReal.ofReal_le_ofReal ?_
  simp only [e2]
  rw [integral_finsetSum _ fun j _ => (h j).1]
  refine (Finset.sum_le_sum fun j _ => (h j).2).trans (le_of_eq ?_)
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Finset.sum_div, ← gap_eq]; rfl

end KDAWrite

section Invariant

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]
  {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C : ℝ} {E : Rounds τ H s0 C}

/-- Two charges that agree wherever `inv` holds add up to the same, if `inv` is kept. -/
lemma walk_congr_on (c : Claims τ M E) (T : Kernel (S × A) Y) {tr : Z → Z} {f g : Full S Z → ℝ≥0∞} {inv : Full S Z → Prop}
    (hk : ∀ x a y, inv x → inv (next τ M tr H x a y)) (h : ∀ x, inv x → f x = g x) : ∀ n x, inv x → walk tr c T f n x = walk tr c T g n x
  | 0, _, _ => rfl
  | n + 1, x, hx => by
    rw [walk, walk, h x hx]
    congr 1
    exact lintegral_congr fun y => walk_congr_on c T hk h n _ (hk _ _ _ hx)

end Invariant

section Accounts

attribute [local irreducible] misfit gap lesson trail

variable {S A Θ Λ k m : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] [MeasurableSpace Λ] [Fintype k] [DecidableEq k]
  [Fintype m] [DecidableEq m] [Nonempty k] [Finite A] [Nonempty A]
  {τ : Task S A (m → ℝ)} {H : ℕ} {s0 : S} {C κ ℓ : ℝ} {E : Rounds τ H s0 C} {G : Setup (Θ × S) A k m} {hκ : 0 ≤ κ} {Q : Notes S A (m → ℝ) Λ}
  {μ : S → A → m → ℝ} {hμ : Measurable fun p : S × A => μ p.1 p.2}

/-! ### 10. What a change of features costs -/

/-- `log det P`. -/
noncomputable def size (z : LBel k m Θ Λ) : ℝ := Real.log z.1.1.1.det

omit [Nonempty k] [DecidableEq m] in
lemma size_meas : Measurable (size : LBel k m Θ Λ → ℝ) := by
  have hP : Measurable fun z : LBel k m Θ Λ => z.1.1.1 := measurable_subtypeVal.comp measurable_fst.fst
  exact (meas_det hP).log

/-- How much `log det P` rises when the trainer swaps features, summed over the swaps, in the mean over the agent's life. Falls do not count. -/
noncomputable def swell (tr : LBel k m Θ Λ → LBel k m Θ Λ) (c : Claims τ (learnMemo G κ hκ Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    (n : ℕ) (x0 : Full S (LBel k m Θ Λ)) : ℝ≥0∞ :=
  walk tr c (truth G.v G.v_pos μ hμ) (dusk c (truth G.v G.v_pos μ hμ) fun z => ENNReal.ofReal (size (tr z) - size z)) n x0

/-- How much farther the memory is from its readout after a swap than before, summed over the swaps, in the mean over the agent's life. -/
noncomputable def jolt (tr : LBel k m Θ Λ → LBel k m Θ Λ) (c : Claims τ (learnMemo G κ hκ Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    (W : Θ → m → k → ℝ) (n : ℕ) (x0 : Full S (LBel k m Θ Λ)) : ℝ≥0∞ :=
  walk tr c (truth G.v G.v_pos μ hμ) (dusk c (truth G.v G.v_pos μ hμ) fun z => ENNReal.ofReal (gap W (tr z) - gap W z)) n x0

/-- What keeps `log det P` from falling below `-K`: a property `ok n z`, with `n` steps left, that no write and no swap breaks. -/
structure Floor (G : Setup (Θ × S) A k m) (Q : Notes S A (m → ℝ) Λ) (tr : LBel k m Θ Λ → LBel k m Θ Λ) (K : ℝ) where
  ok : ℕ → LBel k m Θ Λ → Prop
  write : ∀ {n z} s a y, ok (n + 1) z → ok n ((learnMemo G 0 le_rfl Q).upd z s a y)
  swap : ∀ {n z}, ok n z → ok n (tr z)
  low : ∀ {n z}, ok n z → 0 ≤ size z + K

/-- **What a life teaches** is at most the room under the prior plus the rises of `log det P` at the swaps. -/
theorem taught_le {tr : LBel k m Θ Λ → LBel k m Θ Λ} (htr : Measurable tr) (c : Claims τ (learnMemo G κ hκ Q) E)
    (hμ : Measurable fun p : S × A => μ p.1 p.2) {K : ℝ} (F : Floor G Q tr K) (n : ℕ) (x : Full S (LBel k m Θ Λ)) (hx : F.ok n x.2.1) :
    taught tr c hμ n x ≤ ENNReal.ofReal (size x.2.1 + K) + swell tr c hμ n x := by
  have ms := size_meas (k := k) (m := m) (Θ := Θ) (Λ := Λ)
  have mf : Measurable fun z : LBel k m Θ Λ => ENNReal.ofReal (size z + K) := (ms.add_const K).ennreal_ofReal
  have mr : Measurable fun z : LBel k m Θ Λ => ENNReal.ofReal (size (tr z) - size z) := ((ms.comp htr).sub ms).ennreal_ofReal
  refine spend_sum (f := fun z : LBel k m Θ Λ => ENNReal.ofReal (size z + K)) c (truth G.v G.v_pos μ hμ) htr mf mr (ok := F.ok)
    (fun n z s a y h => F.write s a y h) (fun n z h => F.swap h) (fun n x h => ?_) (fun n z h => ?_) n x hx
  · have e : ∀ y, size ((learnMemo G κ hκ Q).upd x.2.1 x.1 (c.play x) y) = size x.2.1 - lesson G x.2.1 x.1 (c.play x) := fun y => by
      have := logdet_step (φ := G.φ (x.2.1.2.1, x.1) (c.play x)) G.v_pos x.2.1.1.1.2
      unfold lesson
      change Real.log (Belief.stepP G.v (G.φ (x.2.1.2.1, x.1) (c.play x)) x.2.1.1.1.1).det = Real.log x.2.1.1.1.1.det
        - Real.log (1 + G.φ (x.2.1.2.1, x.1) (c.play x) ⬝ᵥ x.2.1.1.1.1 *ᵥ G.φ (x.2.1.2.1, x.1) (c.play x) / G.v)
      linarith
    simp only [e]
    rw [lintegral_const, measure_univ, mul_one]
    have l0 := F.low (F.write x.1 (c.play x) 0 h)
    have e' := e 0
    change size ((learnMemo G 0 le_rfl Q).upd x.2.1 x.1 (c.play x) 0) = _ at e'
    rw [e'] at l0
    rw [← ENNReal.ofReal_add (lesson_nonneg G _ _ _) l0]
    exact ENNReal.ofReal_le_ofReal (by linarith)
  · refine le_trans (ENNReal.ofReal_le_ofReal ?_) ENNReal.ofReal_add_le
    linarith

/-- The network in use is the network the live memory is written in. -/
def tuned (x : Full S (LBel k m Θ Λ)) : Prop := x.2.2.1.2.1 = x.2.1.2.1

lemma tuned_next {tr : LBel k m Θ Λ → LBel k m Θ Λ} (x : Full S (LBel k m Θ Λ)) (a : A) (y : m → ℝ) (h : tuned x) :
    tuned (next τ (learnMemo G κ hκ Q) tr H x a y) := by
  unfold tuned next at *; split_ifs
  · rfl
  · exact h

/-- **How far the memory drifts from its readout.** At every episode start it is, in the mean, at most as far as at first, plus `m` times the
lessons, plus the squared misfit at the agent's own steps over `v`, plus the jolts of the swaps. -/
theorem errs_le (hH : 0 < H) {tr : LBel k m Θ Λ → LBel k m Θ Λ} (htr : Measurable tr) (c : Claims τ (learnMemo G κ hκ Q) E)
    (hμ : Measurable fun p : S × A => μ p.1 p.2) {W : Θ → m → k → ℝ} (hW : Measurable W) (z0 : LBel k m Θ Λ) (N : ℕ) :
    errs tr c hμ W (N * H) (s0, z0, z0, H) ≤ N * (ENNReal.ofReal (gap W z0) + (Fintype.card m * taught tr c hμ (N * H) (s0, z0, z0, H)
      + ENNReal.ofReal G.v⁻¹ * own tr c hμ W (N * H) (s0, z0, z0, H) + jolt tr c hμ W (N * H) (s0, z0, z0, H))) := by
  have hv := G.v_pos
  set T := truth G.v G.v_pos μ hμ with hT
  have mg : Measurable fun z : LBel k m Θ Λ => gap W z := gap_meas hW
  have mf : Measurable fun z : LBel k m Θ Λ => ENNReal.ofReal (gap W z) := mg.ennreal_ofReal
  have mr : Measurable fun z : LBel k m Θ Λ => ENNReal.ofReal (gap W (tr z) - gap W z) := ((mg.comp htr).sub mg).ennreal_ofReal
  have mt := taught_meas c
  let o' : Full S (LBel k m Θ Λ) → ℝ≥0∞ := fun x => ENNReal.ofReal (misfit G μ W x.2.1.2.1 x.1 (c.play x))
  have mo' : Measurable o' := by
    have p : Measurable fun x : Full S (LBel k m Θ Λ) => (x.2.1.2.1, (x.1, c.play x)) :=
      measurable_snd.fst.snd.fst.prodMk (measurable_fst.prodMk (play_meas c))
    exact ((misfit_meas (hμ := hμ) G hW).comp p).ennreal_ofReal
  have eo : walk tr c T o' (N * H) (s0, z0, z0, H) = own tr c hμ W (N * H) (s0, z0, z0, H) :=
    walk_congr_on c T (inv := tuned) (fun x a y h => tuned_next x a y h) (fun x h => by simp only [o']; rw [show x.2.1.2.1 = x.2.2.1.2.1 from h.symm]) _ _ rfl
  let w : Full S (LBel k m Θ Λ) → ℝ≥0∞ := fun x =>
    Fintype.card m * ENNReal.ofReal (lesson G x.2.1 x.1 (c.play x)) + ENNReal.ofReal G.v⁻¹ * o' x
  have mw : Measurable w := (mt.const_mul _).add (mo'.const_mul _)
  have h := drift_sum (f := fun z : LBel k m Θ Λ => ENNReal.ofReal (gap W z)) c T htr mf mr mw (fun x => ?_) (fun z => ?_) (N * H) (s0, z0, z0, H)
  · rw [errs]
    refine h.trans (le_of_eq ?_)
    dsimp only
    rw [starts_eq hH, walk_add htr c T mw (dusk_meas c T mr), walk_add htr c T (mt.const_mul _) (mo'.const_mul _), walk_mul htr c T mt,
      walk_mul htr c T mo', eo]
    rfl
  · refine (gap_write (hμ := hμ) x.2.1 x.1 (c.play x)).trans (le_of_eq ?_)
    have m0 := misfit_nonneg G μ W x.2.1.2.1 x.1 (c.play x)
    have l0 := lesson_nonneg G x.2.1 x.1 (c.play x)
    have g0 := gap_nonneg W x.2.1
    rw [ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_add g0 (by positivity), ENNReal.ofReal_mul (by positivity),
      ENNReal.ofReal_natCast, add_assoc, div_eq_inv_mul, ENNReal.ofReal_mul (by positivity)]
  · refine le_trans (ENNReal.ofReal_le_ofReal ?_) ENNReal.ofReal_add_le
    linarith

/-! ### 11. The rate, for any trainer -/

/-- The rate, from a bound `J` on what the life teaches and `N B` on the memory's errors at the episode starts. -/
theorem rate_of {β J B θ D X : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hθ : 0 < θ)
    (hcap : ∀ h, Measurable (E.cap h)) {tr : LBel k m Θ Λ → LBel k m Θ Λ} (htr : Measurable tr)
    (c : Claims τ (learnMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    {W : Θ → m → k → ℝ} (hW : Measurable W) {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) (z0 : LBel k m Θ Λ)
    (B0 : 0 ≤ B) (D0 : 0 ≤ D) (X0 : 0 ≤ X)
    (hA : errs tr c hμ W (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal (N * B)) (hI : taught tr c hμ (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal J)
    (hD : own tr c hμ W (N * H) (s0, z0, z0, H) + plan tr c hμ W g (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal D)
    (hX : slips tr c hμ g (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal X) (hβB : (1 + θ) * B ≤ β) :
    N * worth τ (truth G.v G.v_pos μ hμ) g H s0 -
        (real τ (truth G.v G.v_pos μ hμ)).ret s0 (agent c htr (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + C * √(16 / 3 * (1 + θ⁻¹) * (N * D / G.v)) + X := by
  have κ0 := scale_pos hC hℓ hβ hJ hN
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have h := learned_loss_real κ0 hℓ hC hH hcap htr c hμ hW hg hθ z0 hN (by positivity) hJ.le D0 X0 hA hI hD hX
  refine h.trans ?_
  have b := balance hC hℓ hβ hJ hN
  have a1 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hβB n0.le) (show 0 ≤ C ^ 2 / (6 * scale C ℓ β J N) by positivity)
  have e : (1 + θ) * (N * B) = N * ((1 + θ) * B) := by ring
  rw [e]; linarith

/-- **The rate on learned features, for any trainer.** `J` bounds the room under the prior plus the rises `V` of `log det P` at the swaps; `β`
bounds `1 + θ` times the first distance to the readouts, `m J`, the squared misfit `D / v` and the jolts `U`. -/
theorem learned_rate {β J V U K θ D X : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hθ : 0 < θ)
    (hcap : ∀ h, Measurable (E.cap h)) {tr : LBel k m Θ Λ → LBel k m Θ Λ} (htr : Measurable tr) (F : Floor G Q tr K)
    (c : Claims τ (learnMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    {W : Θ → m → k → ℝ} (hW : Measurable W) {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) (z0 : LBel k m Θ Λ) (hz : F.ok (N * H) z0)
    (V0 : 0 ≤ V) (U0 : 0 ≤ U) (D0 : 0 ≤ D) (X0 : 0 ≤ X)
    (hV : swell tr c hμ (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal V) (hU : jolt tr c hμ W (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal U)
    (hD : own tr c hμ W (N * H) (s0, z0, z0, H) + plan tr c hμ W g (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal D)
    (hX : slips tr c hμ g (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal X)
    (hJV : size z0 + K + V ≤ J) (hβJ : (1 + θ) * (gap W z0 + Fintype.card m * J + D / G.v + U) ≤ β) :
    N * worth τ (truth G.v G.v_pos μ hμ) g H s0 -
        (real τ (truth G.v G.v_pos μ hμ)).ret s0 (agent c htr (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + C * √(16 / 3 * (1 + θ⁻¹) * (N * D / G.v)) + X := by
  have hv := G.v_pos
  have g0 := gap_nonneg W z0
  have r0 := F.low hz
  have t : taught tr c hμ (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal J := by
    refine (taught_le htr c hμ F _ _ hz).trans ((add_le_add le_rfl hV).trans ?_)
    rw [← ENNReal.ofReal_add r0 V0]
    exact ENNReal.ofReal_le_ofReal hJV
  have B0 : 0 ≤ gap W z0 + Fintype.card m * J + D / G.v + U := by positivity
  refine rate_of hC hℓ hβ hJ hN hH hθ hcap htr c hμ hW hg z0 B0 D0 X0 ?_ t hD hX hβJ
  refine (errs_le hH htr c hμ hW z0 N).trans ?_
  have o : own tr c hμ W (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal D := le_self_add.trans hD
  calc _ ≤ (N : ℝ≥0∞) * (ENNReal.ofReal (gap W z0) + (Fintype.card m * ENNReal.ofReal J + ENNReal.ofReal G.v⁻¹ * ENNReal.ofReal D
        + ENNReal.ofReal U)) := by gcongr
    _ = _ := by
      rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_natCast (Fintype.card m), ← ENNReal.ofReal_mul (by positivity),
        ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) U0, ← ENNReal.ofReal_add g0 (by positivity),
        ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity)]
      congr 1; ring

end Accounts

/-! ### 12. The volume of a memory, and carrying it over -/

/-- Episode ends among the next `n` steps, when `c` steps of the present episode are left. -/
def ends (H : ℕ) : ℕ → ℕ → ℕ
  | 0, _ => 0
  | n + 1, c => (if c ≤ 1 then 1 else 0) + ends H n (if c ≤ 1 then H else c - 1)

lemma ends_eq {H : ℕ} (hH : 0 < H) (q : ℕ) : ends H (q * H) H = q := by
  induction q with
  | zero => simp [ends]
  | succ q ih =>
    have h : ∀ j, ends H (q * H + (j + 1)) (j + 1) = q + 1 := by
      intro j
      induction j with
      | zero => rw [← add_assoc, ends]; simp only [zero_add, le_refl, ite_true]; rw [ih]; ring
      | succ j ihj => rw [← add_assoc, ends, ite_eq_right (show ¬ j + 1 + 1 ≤ 1 by omega), ite_eq_right (show ¬ j + 1 + 1 ≤ 1 by omega), Nat.add_sub_cancel, ihj]; ring
    obtain ⟨j, rfl⟩ : ∃ j, H = j + 1 := ⟨H - 1, by omega⟩
    exact (congrArg (fun n => ends (j + 1) n (j + 1)) (Nat.succ_mul q (j + 1))).trans (h j)

section Ends

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]
  {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C : ℝ} {E : Rounds τ H s0 C}

/-- A cost of at most `b` per swap adds up to at most `b` times the episodes. -/
lemma dusk_le (c : Claims τ M E) (T : Kernel (S × A) Y) [IsMarkovKernel T] {tr : Z → Z} {r : Z → ℝ≥0∞} {ok : ℕ → Z → Prop} {b : ℝ≥0∞}
    (k1 : ∀ n z s a y, ok (n + 1) z → ok n (M.upd z s a y)) (k2 : ∀ n z, ok n z → ok n (tr z)) (h : ∀ n z, ok n z → r z ≤ b) :
    ∀ n x, ok n x.2.1 → walk tr c T (dusk c T r) n x ≤ ends H n x.2.2.2 * b
  | 0, x, _ => by simp [walk]
  | n + 1, x, hx => by
    have on : ∀ y, ok n (next τ M tr H x (c.play x) y).2.1 := fun y => by
      rw [next_live']; split_ifs
      · exact k2 _ _ (k1 _ _ _ _ _ hx)
      · exact k1 _ _ _ _ _ hx
    have ih := lintegral_mono (μ := T (x.1, c.play x)) fun y => dusk_le c T k1 k2 h n _ (on y)
    simp only [next_clock'] at ih
    rw [lintegral_const, measure_univ, mul_one] at ih
    rw [walk, ends]
    push_cast
    rw [add_mul]
    refine add_le_add ?_ ih
    unfold dusk
    split_ifs
    · refine (lintegral_mono fun y => h n _ (k1 _ _ _ _ _ hx)).trans (le_of_eq ?_)
      rw [lintegral_const, measure_univ]; simp
    · simp

end Ends

section Size

variable {k : Type*} [Fintype k] [DecidableEq k] [Nonempty k] {P P' : Matrix k k ℝ}

omit [Nonempty k] in
open scoped MatrixOrder Matrix.Norms.L2Operator in
lemma exists_root (hP : P.PosDef) : ∃ R : Matrix k k ℝ, P = Rᴴ * R :=
  CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hP.posSemidef.nonneg

/-- **Only relative change counts.** If no variance grows by more than the factor `r`, `log det P` rises by at most `d log r`. -/
theorem size_rel {r : ℝ} (hP : P.PosDef) (hP' : P'.PosDef) (h : (r • P - P').PosSemidef) :
    Real.log P'.det ≤ Real.log P.det + Fintype.card k * Real.log r := by
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  obtain ⟨R, hR⟩ := exists_root hP.inv
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have dR : R.det * R.det = P⁻¹.det := by rw [hR, det_mul, conjTranspose_eq_transpose_of_trivial, det_transpose]
  have dP : 0 < P⁻¹.det := hP.inv.det_pos
  have dR0 : R.det ≠ 0 := fun h0 => by rw [h0, zero_mul] at dR; exact dP.ne dR
  have uR : IsUnit R.det := isUnit_iff_ne_zero.2 dR0
  have one : R * P * Rᴴ = 1 := by
    have h1 : Rᴴ * R * P = 1 := by rw [← hR, nonsing_inv_mul _ hu]
    have h2 : (R * P) * Rᴴ = 1 := by
      rw [mul_eq_one_comm, ← Matrix.mul_assoc]; exact h1
    exact h2
  have hM : (R * P' * Rᴴ).PosDef := hP'.mul_mul_conjTranspose_same (vecMul_injective_of_isUnit ((Matrix.isUnit_iff_isUnit_det _).2 uR))
  have h1 := (h.mul_mul_conjTranspose_same R).trace_nonneg
  have e1 : R * (r • P - P') * Rᴴ = r • 1 - R * P' * Rᴴ := by rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, one]
  rw [e1, trace_sub, trace_smul, trace_one, smul_eq_mul] at h1
  have tM := hM.trace_pos
  have h2 := logdet_le_trace hM
  have dM : (R * P' * Rᴴ).det = P'.det / P.det := by
    rw [det_mul, det_mul, conjTranspose_eq_transpose_of_trivial, det_transpose, mul_right_comm, dR, det_nonsing_inv, Ring.inverse_eq_inv']; field_simp
  rw [dM, Real.log_div hP'.det_pos.ne' hP.det_pos.ne'] at h2
  have h3 : Real.log ((R * P' * Rᴴ).trace / Fintype.card k) ≤ Real.log r :=
    Real.log_le_log (by positivity) ((div_le_iff₀ hd).2 (by linarith))
  have := mul_le_mul_of_nonneg_left h3 hd.le
  linarith

end Size

section Carry

attribute [local irreducible] misfit lesson trail

variable {S A Θ Λ k m : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] [MeasurableSpace Λ] [Fintype k] [DecidableEq k]
  [Fintype m] [DecidableEq m] [Nonempty k] [Finite A] [Nonempty A]
  {τ : Task S A (m → ℝ)} {H : ℕ} {s0 : S} {C κ ℓ : ℝ} {E : Rounds τ H s0 C} {G : Setup (Θ × S) A k m} {hκ : 0 ≤ κ} {Q : Notes S A (m → ℝ) Λ}
  {μ : S → A → m → ℝ} {hμ : Measurable fun p : S × A => μ p.1 p.2}

/-- `d log (t / d)`: how far `log det P` can fall while the total precision stays under `t`. -/
noncomputable def depth (k : Type*) [Fintype k] (t : ℝ) : ℝ := Fintype.card k * Real.log (t / Fintype.card k)

lemma low_of_trace {t : ℝ} (z : LBel k m Θ Λ) (h : (z.1.1.1)⁻¹.trace ≤ t) : 0 ≤ size z + depth k t := by
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have h1 := logdet_le_trace z.1.1.2.inv
  rw [det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv] at h1
  have h2 := mul_le_mul_of_nonneg_left (Real.log_le_log (div_pos z.1.1.2.inv.trace_pos hd) (div_le_div_of_nonneg_right h hd.le)) hd.le
  unfold size depth; linarith

/-- A trainer that never takes coverage away keeps `log det P` above the floor that bounded features set. -/
noncomputable def growing {L : ℝ} (hL0 : 0 ≤ L) (hL : ∀ x a, G.φ x a ⬝ᵥ G.φ x a ≤ L) {tr : LBel k m Θ Λ → LBel k m Θ Λ}
    (hup : ∀ z, ((tr z).1.1.1 - z.1.1.1).PosSemidef) (t : ℝ) : Floor G Q tr (depth k t) where
  ok n z := (z.1.1.1)⁻¹.trace + n * (L / G.v) ≤ t
  write {n z} s a y h := by
    have e := trace_step (φ := G.φ (z.2.1, s) a) G.v_pos z.1.1.2
    change (Belief.stepP G.v (G.φ (z.2.1, s) a) z.1.1.1)⁻¹.trace + _ ≤ _
    rw [e]
    have := div_le_div_of_nonneg_right (hL (z.2.1, s) a) G.v_pos.le
    push_cast at h; linarith
  swap {n z} h := (add_le_add_left (trace_inv_anti z.1.1.2 (tr z).1.1.2 (hup z)) _).trans h
  low {n z} h := low_of_trace z (le_trans (le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg n) (div_nonneg hL0 G.v_pos.le))) h)

/-- The trainer that picks a new network from all that is written down and keeps `(P, S)`, with `ρ` added to every variance. -/
noncomputable def carry (ρ : ℝ) (hρ : 0 < ρ) (pick : LBel k m Θ Λ → Θ) (z : LBel k m Θ Λ) : LBel k m Θ Λ :=
  ((⟨z.1.1.1 + ρ • 1, z.1.1.2.add (PosDef.one.smul hρ)⟩, z.1.2), (pick z, z.2.2))

omit [Nonempty k] [DecidableEq m] in
lemma carry_meas {ρ : ℝ} (hρ : 0 < ρ) {pick : LBel k m Θ Λ → Θ} (hp : Measurable pick) : Measurable (carry (k := k) (m := m) ρ hρ pick) := by
  have hP : Measurable fun z : LBel k m Θ Λ => z.1.1.1 := measurable_subtypeVal.comp measurable_fst.fst
  exact ((Measurable.subtype_mk (hP.add_const _)).prodMk measurable_fst.snd).prodMk (hp.prodMk measurable_snd.snd)

/-- When the readout moves by `d`, the memory that is carried over is farther off by at most `|d|² / ρ`. -/
lemma carry_gap {ρ : ℝ} (hρ : 0 < ρ) (pick : LBel k m Θ Λ → Θ) (W : Θ → m → k → ℝ) (z : LBel k m Θ Λ) :
    gap W (carry ρ hρ pick z) ≤ gap W z + (∑ j, (W (pick z) j - W z.2.1 j) ⬝ᵥ (W (pick z) j - W z.2.1 j)) / ρ := by
  rw [gap_eq, gap_eq, Finset.sum_div, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun j _ => ?_
  have hD : (ρ • (1 : Matrix k k ℝ)).PosDef := PosDef.one.smul hρ
  have h := energy_add_le z.1.1.2 hD (W z.2.1 j - fun i => z.1.2 i j) (W (pick z) j - W z.2.1 j)
  have e : (ρ • (1 : Matrix k k ℝ))⁻¹ = ρ⁻¹ • 1 := by
    refine Matrix.inv_eq_right_inv ?_
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, Matrix.mul_one, mul_inv_cancel₀ hρ.ne', one_smul]
  rw [e, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, ← div_eq_inv_mul] at h
  have e2 : (W z.2.1 j - fun i => z.1.2 i j) + (W (pick z) j - W z.2.1 j) = W (pick z) j - fun i => z.1.2 i j := by abel
  rw [e2] at h
  exact h

/-- **The rate when the memory is carried over.** Features may change after every episode in any way that moves their readout by at most `Δ`
(root of the squared distance, all outputs together). `t` bounds the total precision a life can build up. With `ρ = Δ / √t` added to every
variance at each swap, the volume handed back and the extra error are each at most `N Δ √t`. The agent does not know `W`, so that it moves little is
an assumption. -/
theorem carry_rate {β J L t Δ θ D X : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hθ : 0 < θ)
    (hcap : ∀ h, Measurable (E.cap h)) (hL0 : 0 ≤ L) (hL : ∀ x a, G.φ x a ⬝ᵥ G.φ x a ≤ L) (ht : 0 < t) (hΔ : 0 < Δ)
    {pick : LBel k m Θ Λ → Θ} (hp : Measurable pick)
    (c : Claims τ (learnMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    {W : Θ → m → k → ℝ} (hW : Measurable W) {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) (z0 : LBel k m Θ Λ)
    (hz : (z0.1.1.1)⁻¹.trace + (N * H : ℕ) * (L / G.v) ≤ t)
    (hmove : ∀ z, ∑ j, (W (pick z) j - W z.2.1 j) ⬝ᵥ (W (pick z) j - W z.2.1 j) ≤ Δ ^ 2)
    (D0 : 0 ≤ D) (X0 : 0 ≤ X)
    (hD : own (carry (Δ / √t) (div_pos hΔ (Real.sqrt_pos.2 ht)) pick) c hμ W (N * H) (s0, z0, z0, H)
      + plan (carry (Δ / √t) (div_pos hΔ (Real.sqrt_pos.2 ht)) pick) c hμ W g (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal D)
    (hX : slips (carry (Δ / √t) (div_pos hΔ (Real.sqrt_pos.2 ht)) pick) c hμ g (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal X)
    (hJV : size z0 + depth k t + N * (Δ * √t) ≤ J)
    (hβJ : (1 + θ) * (gap W z0 + Fintype.card m * J + D / G.v + N * (Δ * √t)) ≤ β) :
    N * worth τ (truth G.v G.v_pos μ hμ) g H s0 -
        (real τ (truth G.v G.v_pos μ hμ)).ret s0 (agent c (carry_meas (div_pos hΔ (Real.sqrt_pos.2 ht)) hp) (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + C * √(16 / 3 * (1 + θ⁻¹) * (N * D / G.v)) + X := by
  have hv := G.v_pos
  have q0 : 0 < √t := Real.sqrt_pos.2 ht
  have hρ : 0 < Δ / √t := by positivity
  have hup : ∀ z : LBel k m Θ Λ, ((carry (Δ / √t) hρ pick z).1.1.1 - z.1.1.1).PosSemidef := fun z => by
    have e : (carry (Δ / √t) hρ pick z).1.1.1 - z.1.1.1 = (Δ / √t) • 1 := by unfold carry; simp
    rw [e]; exact PosSemidef.one.smul hρ.le
  let F : Floor G Q (carry (Δ / √t) hρ pick) (depth k t) := growing hL0 hL hup t
  have w1 : ∀ n z s a y, F.ok (n + 1) z → F.ok n ((learnMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q).upd z s a y) :=
    fun n z s a y h => F.write s a y h
  have v1 : ∀ n z, F.ok n z → ENNReal.ofReal (size (carry (Δ / √t) hρ pick z) - size z) ≤ ENNReal.ofReal (Δ * √t) := fun n z h => by
    refine ENNReal.ofReal_le_ofReal ?_
    have h1 := log_det_add_le z.1.1.2 hρ.le
    have h2 : (z.1.1.1)⁻¹.trace ≤ t := le_trans (le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg n) (div_nonneg hL0 hv.le))) h
    have h3 := mul_le_mul_of_nonneg_left h2 hρ.le
    have e : Δ / √t * t = Δ * √t := by
      rw [div_mul_eq_mul_div, div_eq_iff q0.ne', mul_assoc, Real.mul_self_sqrt ht.le]
    unfold size carry
    dsimp only
    linarith
  have u1 : ∀ n z, F.ok n z → ENNReal.ofReal (gap W (carry (Δ / √t) hρ pick z) - gap W z) ≤ ENNReal.ofReal (Δ * √t) := fun n z _ => by
    refine ENNReal.ofReal_le_ofReal ?_
    have h1 := carry_gap hρ pick W z
    have h2 := div_le_div_of_nonneg_right (hmove z) hρ.le
    have e : Δ ^ 2 / (Δ / √t) = Δ * √t := by field_simp
    linarith
  have e : (N : ℝ≥0∞) * ENNReal.ofReal (Δ * √t) = ENNReal.ofReal (N * (Δ * √t)) := by
    rw [ENNReal.ofReal_mul (Nat.cast_nonneg N), ENNReal.ofReal_natCast]
  refine learned_rate hC hℓ hβ hJ hN hH hθ hcap (carry_meas hρ hp) F c hμ hW hg z0 hz (V := N * (Δ * √t)) (U := N * (Δ * √t))
    (by positivity) (by positivity) D0 X0 ?_ ?_ hD hX hJV hβJ
  · have h := dusk_le (H := H) (s0 := s0) c (truth G.v G.v_pos μ hμ) (tr := carry (Δ / √t) hρ pick) w1 (fun n z h => F.swap h) v1 (N * H) (s0, z0, z0, H) hz
    rw [ends_eq hH, e] at h; exact h
  · have h := dusk_le (H := H) (s0 := s0) c (truth G.v G.v_pos μ hμ) (tr := carry (Δ / √t) hρ pick) w1 (fun n z h => F.swap h) u1 (N * H) (s0, z0, z0, H) hz
    rw [ends_eq hH, e] at h; exact h

end Carry

/-! ### 13. One write, seen through an exponential -/

section Exp

lemma tilt_le {v s b c u : ℝ} (hv : 0 < v) (hs : 0 < s) (t : ℝ) :
    Real.exp (((t - c) ^ 2 / v - (t - u) ^ 2 / s) / 4) * Belief.normal b v t ≤
      Real.exp (Real.log (s / v) / 4 + (b - c) ^ 2 / (2 * v)) * ((Belief.normal u s t + Belief.normal (2 * b - c) v t) / 2) := by
  set N1 := Belief.normal u s t
  set N2 := Belief.normal (2 * b - c) v t
  set K := Real.exp (Real.log (s / v) / 4 + (b - c) ^ 2 / (2 * v))
  have p1 : 0 ≤ N1 := by simp only [N1]; unfold Belief.normal; positivity
  have p2 : 0 ≤ N2 := by simp only [N2]; unfold Belief.normal; positivity
  have p0 : 0 ≤ Belief.normal b v t := by unfold Belief.normal; positivity
  have K0 : 0 < K := Real.exp_pos _
  refine le_of_sq_le_sq ?_ (by positivity)
  have key : (Real.exp (((t - c) ^ 2 / v - (t - u) ^ 2 / s) / 4) * Belief.normal b v t) ^ 2 = K ^ 2 * (N1 * N2) := by
    simp only [K, N1, N2]
    unfold Belief.normal
    have r : √(2 * Real.pi * s) = √(s / v) * √(2 * Real.pi * v) := by
      rw [← Real.sqrt_mul (by positivity)]; congr 1; field_simp
    have q : Real.exp (Real.log (s / v) / 2) = √(s / v) := by
      rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos (by positivity)]; congr 1; ring
    have w0 : 0 < √(s / v) := Real.sqrt_pos.2 (by positivity)
    have w1 : 0 < √(2 * Real.pi * v) := Real.sqrt_pos.2 (by positivity)
    have a1 : Real.exp (Real.log (s / v) / 4 + (b - c) ^ 2 / (2 * v)) ^ 2 = √(s / v) * Real.exp ((b - c) ^ 2 / v) := by
      rw [← q, ← Real.exp_natCast_mul, ← Real.exp_add]; congr 1; push_cast; field_simp; ring
    rw [a1, r, mul_pow, mul_pow, ← Real.exp_natCast_mul, ← Real.exp_natCast_mul]
    have e1 : Real.exp ((2 : ℕ) * (((t - c) ^ 2 / v - (t - u) ^ 2 / s) / 4)) * Real.exp ((2 : ℕ) * (-(v⁻¹ * (t - b) ^ 2) / 2)) =
        Real.exp ((b - c) ^ 2 / v) * (Real.exp (-(s⁻¹ * (t - u) ^ 2) / 2) * Real.exp (-(v⁻¹ * (t - (2 * b - c)) ^ 2) / 2)) := by
      rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; push_cast; field_simp; ring
    calc _ = (√(2 * Real.pi * v))⁻¹ ^ 2 * (Real.exp ((2 : ℕ) * (((t - c) ^ 2 / v - (t - u) ^ 2 / s) / 4)) * Real.exp ((2 : ℕ) * (-(v⁻¹ * (t - b) ^ 2) / 2))) := by ring
      _ = _ := by rw [e1]; field_simp
  rw [key]
  have : N1 * N2 ≤ ((N1 + N2) / 2) ^ 2 := by nlinarith [sq_nonneg (N1 - N2)]
  calc K ^ 2 * (N1 * N2) ≤ K ^ 2 * ((N1 + N2) / 2) ^ 2 := mul_le_mul_of_nonneg_left this (by positivity)
    _ = _ := by ring

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] {v : ℝ} {φ : k → ℝ}

/-- Squared distance of `(P, S)` from the readout `w`. -/
noncomputable def far (b : {P : Matrix k k ℝ // P.PosDef} × Matrix k m ℝ) (w : m → k → ℝ) : ℝ := ∑ j, Belief.energy b.1.1 (fun i => b.2 i j) (w j)

/-- `(P, S)` after one write. -/
noncomputable def write (hv : 0 < v) (φ : k → ℝ) (y : m → ℝ) (b : {P : Matrix k k ℝ // P.PosDef} × Matrix k m ℝ) :
    {P : Matrix k k ℝ // P.PosDef} × Matrix k m ℝ := (⟨Belief.stepP v φ b.1.1, Belief.stepP_posDef hv b.1.2⟩, Belief.stepS v φ y b.1.1 b.2)

/-- **One write, seen through an exponential.** For a readout fixed before the outcome is drawn, the rise of the distance, less `m` lessons and
twice the squared misfit over `v`, has an exponential of a quarter that is at most one in the mean. -/
lemma far_exp (hv : 0 < v) (b : {P : Matrix k k ℝ // P.PosDef} × Matrix k m ℝ) (w : m → k → ℝ) (μ : m → ℝ) :
    ∫⁻ y, ENNReal.ofReal (cloud v μ y) * ENNReal.ofReal (Real.exp ((far (write hv φ y b) w - far b w
      - Fintype.card m * Real.log (1 + φ ⬝ᵥ b.1.1 *ᵥ φ / v) - 2 * (∑ j, (μ j - φ ⬝ᵥ w j) ^ 2) / v) / 4)) ≤ 1 := by
  set s := Belief.spread v b.1.1 φ
  have sp : 0 < s := Belief.spread_pos hv b.1.2
  have e1 : (1 + φ ⬝ᵥ b.1.1 *ᵥ φ / v) = s / v := by simp only [s, Belief.spread]; field_simp
  let u : m → ℝ := fun j => φ ⬝ᵥ fun i => b.2 i j
  let c : m → ℝ := fun j => φ ⬝ᵥ w j
  let h : m → ℝ → ℝ := fun j t => (Belief.normal (u j) s t + Belief.normal (2 * μ j - c j) v t) / 2
  have h0 : ∀ j t, 0 ≤ h j t := fun j t => by simp only [h]; unfold Belief.normal; positivity
  have hi : ∀ j, Integrable (h j) ∧ ∫ t, h j t = 1 := fun j => by
    have a1 := Belief.normal_integral (u j) sp
    have a2 := Belief.normal_integral (2 * μ j - c j) hv
    refine ⟨(a1.1.add a2.1).div_const 2, ?_⟩
    simp only [h]
    rw [integral_div, integral_add a1.1 a2.1, a1.2, a2.2]; norm_num
  have dist : ∀ y, far (write hv φ y b) w - far b w = ∑ j, ((y j - c j) ^ 2 / v - (y j - u j) ^ 2 / s) := fun y => by
    unfold far write
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have := energy_step (φ := φ) hv b.1.2 b.2 (w j) j y
    dsimp only
    rw [this]; simp only [c, u, s]; ring
  have pt : ∀ y, cloud v μ y * Real.exp ((far (write hv φ y b) w - far b w
      - Fintype.card m * Real.log (1 + φ ⬝ᵥ b.1.1 *ᵥ φ / v) - 2 * (∑ j, (μ j - φ ⬝ᵥ w j) ^ 2) / v) / 4) ≤ ∏ j, h j (y j) := fun y => by
    rw [dist, e1]
    have r : (∑ j, ((y j - c j) ^ 2 / v - (y j - u j) ^ 2 / s) - Fintype.card m * Real.log (s / v) - 2 * (∑ j, (μ j - φ ⬝ᵥ w j) ^ 2) / v) / 4 =
        ∑ j, (((y j - c j) ^ 2 / v - (y j - u j) ^ 2 / s) / 4 - (Real.log (s / v) / 4 + (μ j - c j) ^ 2 / (2 * v))) := by
      simp only [c, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Finset.sum_div]
      field_simp; ring
    rw [r, Real.exp_sum, cloud, ← Finset.prod_mul_distrib]
    refine Finset.prod_le_prod₀ (fun j _ => mul_nonneg (by unfold Belief.normal; positivity) (Real.exp_pos _).le) fun j _ => ?_
    have t := tilt_le (b := μ j) (c := c j) (u := u j) hv sp (y j)
    rw [Real.exp_sub, mul_div_assoc', div_le_iff₀ (Real.exp_pos _), mul_comm]
    exact t.trans (le_of_eq (mul_comm _ _))
  have c0 : ∀ y, 0 ≤ cloud v μ y := fun y => Finset.prod_nonneg fun _ _ => by unfold Belief.normal; positivity
  have fi : Integrable (fun y : m → ℝ => ∏ j, h j (y j)) := Integrable.fintype_prod fun j => (hi j).1
  refine (lintegral_mono fun y => (ENNReal.ofReal_mul (c0 y)).symm.le.trans (ENNReal.ofReal_le_ofReal (pt y))).trans ?_
  rw [← ofReal_integral_eq_lintegral_ofReal fi (Filter.Eventually.of_forall fun y => Finset.prod_nonneg fun j _ => h0 j _),
    integral_fintype_prod_volume_eq_prod]
  simp [(hi _).2]

end Exp

section Invariant

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]
  {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C : ℝ} {E : Rounds τ H s0 C}

/-- A charge that is smaller wherever `inv` holds adds up to less, if `inv` is kept. -/
lemma walk_mono_on (c : Claims τ M E) (T : Kernel (S × A) Y) {tr : Z → Z} {f g : Full S Z → ℝ≥0∞} {inv : ℕ → Full S Z → Prop}
    (hk : ∀ n x y, inv (n + 1) x → inv n (next τ M tr H x (c.play x) y)) (h : ∀ n x, inv (n + 1) x → f x ≤ g x) :
    ∀ n x, inv n x → walk tr c T f n x ≤ walk tr c T g n x
  | 0, _, _ => le_rfl
  | n + 1, x, hx => add_le_add (h _ x hx) (lintegral_mono fun _ => walk_mono_on c T hk h n _ (hk _ _ _ hx))

lemma walk_zero (c : Claims τ M E) (T : Kernel (S × A) Y) {tr : Z → Z} : ∀ n x, walk tr c T (fun _ => 0) n x = 0
  | 0, _ => rfl
  | n + 1, x => by simp [walk, walk_zero c T n]

end Invariant

section Replay

variable {S A Θ k m : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m]

/-! ### 14. The stored life, and replaying it -/

/-- The stored life: how many steps, and each step's state, action and outcome. -/
abbrev Tape (S A m : Type*) := ℕ × (ℕ → (S × A) × (m → ℝ))

/-- The notes are the stored life itself. -/
def taping : Notes S A (m → ℝ) (Tape S A m) where
  note l s a y := (l.1 + 1, Function.update l.2 l.1 ((s, a), y))
  note_meas := by
    have h1 : Measurable fun p : (Tape S A m × (S × A)) × (m → ℝ) => p.1.1.1 + 1 := (measurable_of_countable fun n : ℕ => n + 1).comp measurable_fst.fst.fst
    refine h1.prodMk (Measurable.of_eval fun i => ?_)
    have h2 : Measurable fun p : (Tape S A m × (S × A)) × (m → ℝ) => p.1.1.2 i := (measurable_pi_apply i).comp measurable_fst.fst.snd
    have h3 : MeasurableSet {p : (Tape S A m × (S × A)) × (m → ℝ) | i = p.1.1.1} := measurable_fst.fst.fst (measurableSet_eq_fun measurable_const measurable_id)
    have h4 : Measurable fun p : (Tape S A m × (S × A)) × (m → ℝ) => (p.1.2, p.2) := measurable_fst.snd.prodMk measurable_snd
    have e : (fun p : (Tape S A m × (S × A)) × (m → ℝ) => Function.update p.1.1.2 p.1.1.1 ((p.1.2.1, p.1.2.2), p.2) i) =
        fun p => if i = p.1.1.1 then (p.1.2, p.2) else p.1.1.2 i := by
      funext p; rw [Function.update_apply]
    rw [e]; exact Measurable.ite h3 h4 h2

/-- `(P, S)`. -/
abbrev Core (k m : Type*) [Fintype k] [DecidableEq k] := {P : Matrix k k ℝ // P.PosDef} × Matrix k m ℝ

variable (G : Setup (Θ × S) A k m) (prior : Θ → Core k m)

/-- The memory the network `ϑ` gets when the first `n` stored steps are replayed through it, in order, from its prior. -/
noncomputable def replay (ϑ : Θ) : ℕ → (ℕ → (S × A) × (m → ℝ)) → Core k m
  | 0, _ => prior ϑ
  | n + 1, f => write G.v_pos (G.φ (ϑ, (f n).1.1) (f n).1.2) (f n).2 (replay ϑ n f)

/-- Squared misfit of the network `ϑ`, summed over the first `n` stored steps. -/
noncomputable def past (μ : S → A → m → ℝ) (W : Θ → m → k → ℝ) (ϑ : Θ) (n : ℕ) (f : ℕ → (S × A) × (m → ℝ)) : ℝ :=
  ∑ i ∈ Finset.range n, misfit G μ W ϑ (f i).1.1 (f i).1.2

/-- The trainer that picks a new network from the whole stored life, and rebuilds the memory by replaying that life through it. -/
noncomputable def rehearse (pick : LBel k m Θ (Tape S A m) → Θ) (z : LBel k m Θ (Tape S A m)) : LBel k m Θ (Tape S A m) :=
  (replay G prior (pick z) z.2.2.1 z.2.2.2, (pick z, z.2.2))

variable {G prior}

lemma replay_congr (ϑ : Θ) {f g : ℕ → (S × A) × (m → ℝ)} : ∀ n, (∀ i < n, f i = g i) → replay G prior ϑ n f = replay G prior ϑ n g
  | 0, _ => rfl
  | n + 1, h => by
    rw [replay, replay, h n (Nat.lt_succ_self n), replay_congr ϑ n fun i hi => h i (hi.trans (Nat.lt_succ_self n))]

lemma replay_snoc (ϑ : Θ) (n : ℕ) (f : ℕ → (S × A) × (m → ℝ)) (s : S) (a : A) (y : m → ℝ) :
    replay G prior ϑ (n + 1) (Function.update f n ((s, a), y)) = write G.v_pos (G.φ (ϑ, s) a) y (replay G prior ϑ n f) := by
  rw [replay, Function.update_self, replay_congr ϑ n fun i hi => Function.update_of_ne hi.ne _ _]

omit [DecidableEq k] [DecidableEq m] in
lemma past_snoc (μ : S → A → m → ℝ) (W : Θ → m → k → ℝ) (ϑ : Θ) (n : ℕ) (f : ℕ → (S × A) × (m → ℝ)) (s : S) (a : A) (y : m → ℝ) :
    past G μ W ϑ (n + 1) (Function.update f n ((s, a), y)) = past G μ W ϑ n f + misfit G μ W ϑ s a := by
  rw [past, Finset.sum_range_succ, Function.update_self]
  congr 1
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [Function.update_of_ne (Finset.mem_range.1 hi).ne]

variable [Countable Θ] [MeasurableSingletonClass Θ]

lemma replay_meas_one (ϑ : Θ) : ∀ n, Measurable (replay G prior ϑ n)
  | 0 => measurable_const
  | n + 1 => by
    let Q : Notes S A (m → ℝ) Unit := ⟨fun _ _ _ _ => (), measurable_const⟩
    have h1 : Measurable fun f : ℕ → (S × A) × (m → ℝ) => ((((replay G prior ϑ n f, (ϑ, ())) : LBel k m Θ Unit), ((f n).1.1, (f n).1.2)), (f n).2) := by
      have a1 : Measurable fun f : ℕ → (S × A) × (m → ℝ) => f n := measurable_pi_apply n
      exact (((replay_meas_one ϑ n).prodMk measurable_const).prodMk a1.fst).prodMk a1.snd
    exact ((learnMemo G 0 le_rfl Q).upd_meas.comp h1).fst

lemma replay_meas : Measurable fun p : Θ × Tape S A m => replay G prior p.1 p.2.1 p.2.2 :=
  measurable_from_prod_countable_right fun ϑ => measurable_from_prod_countable_right fun n => replay_meas_one ϑ n

lemma rehearse_meas {pick : LBel k m Θ (Tape S A m) → Θ} (hp : Measurable pick) : Measurable (rehearse G prior pick) := by
  have h1 : Measurable fun z : LBel k m Θ (Tape S A m) => (pick z, z.2.2) := hp.prodMk measurable_snd.snd
  exact (replay_meas.comp h1).prodMk h1

attribute [local irreducible] misfit in
lemma past_meas {μ : S → A → m → ℝ} (hμ : Measurable fun p : S × A => μ p.1 p.2) (W : Θ → m → k → ℝ) (ϑ : Θ) :
    Measurable fun l : Tape S A m => past G μ W ϑ l.1 l.2 := by
  refine measurable_from_prod_countable_right fun n => ?_
  change Measurable fun f : ℕ → (S × A) × (m → ℝ) => ∑ i ∈ Finset.range n, misfit G μ W ϑ (f i).1.1 (f i).1.2
  refine Finset.measurable_sum _ fun i _ => ?_
  have hW : Measurable W := measurable_of_countable W
  have h1 : Measurable fun f : ℕ → (S × A) × (m → ℝ) => (ϑ, (f i).1) := measurable_const.prodMk (measurable_pi_apply i).fst
  have t := misfit_meas (hμ := hμ) G hW
  exact t.comp h1

/-! ### 15. A network chosen after the fact -/

/-- How much more the replayed memory of `ϑ` is off than it should be, a quarter of it. -/
noncomputable def surplus (G : Setup (Θ × S) A k m) (prior : Θ → Core k m) (μ : S → A → m → ℝ) (W : Θ → m → k → ℝ) (ϑ : Θ) (l : Tape S A m) : ℝ :=
  (far (replay G prior ϑ l.1 l.2) (W ϑ) - far (prior ϑ) (W ϑ)
    - Fintype.card m * (Real.log (prior ϑ).1.1.det - Real.log (replay G prior ϑ l.1 l.2).1.1.det) - 2 * past G μ W ϑ l.1 l.2 / G.v) / 4

omit [Countable Θ] [MeasurableSingletonClass Θ] [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace A] in
lemma far_meas [Nonempty k] (w : m → k → ℝ) : Measurable fun b : Core k m => far b w := by
  have h : Measurable fun b : Core k m => (w, ((b, ()) : Bel k m Unit)) := measurable_const.prodMk (measurable_id.prodMk measurable_const)
  have t := (off_meas (k := k) (m := m) (Λ := Unit)).comp h
  have e : (fun b : Core k m => far b w) = fun b => off w ((b, ()) : Bel k m Unit) := by
    funext b; exact Finset.sum_congr rfl fun j _ => energy_symm _ _ _
  rw [e]; exact t

lemma surplus_meas [Nonempty k] {μ : S → A → m → ℝ} (hμ : Measurable fun p : S × A => μ p.1 p.2) (W : Θ → m → k → ℝ) (ϑ : Θ) :
    Measurable (surplus G prior μ W ϑ) := by
  have hr : Measurable fun l : Tape S A m => replay G prior ϑ l.1 l.2 := measurable_from_prod_countable_right fun n => replay_meas_one ϑ n
  have h1 : Measurable fun l : Tape S A m => far (replay G prior ϑ l.1 l.2) (W ϑ) := (far_meas (W ϑ)).comp hr
  have h2 : Measurable fun l : Tape S A m => (replay G prior ϑ l.1 l.2).1.1 := measurable_subtypeVal.comp hr.fst
  have h3 := past_meas (G := G) hμ W ϑ
  exact (((h1.sub_const _).sub (((meas_det h2).log.const_sub _).const_mul _)).sub ((h3.const_mul 2).div_const _)).div_const 4

/-- One more step of life does not raise the mean of `exp` of the surplus, for a network fixed in advance. -/
lemma surplus_step [Nonempty k] {μ : S → A → m → ℝ} (hμ : Measurable fun p : S × A => μ p.1 p.2) (W : Θ → m → k → ℝ) (ϑ : Θ) (l : Tape S A m) (s : S) (a : A) :
    ∫⁻ y, ENNReal.ofReal (Real.exp (surplus G prior μ W ϑ ((taping (S := S) (A := A) (m := m)).note l s a y))) ∂(truth G.v G.v_pos μ hμ (s, a)) ≤
      ENNReal.ofReal (Real.exp (surplus G prior μ W ϑ l)) := by
  have hv := G.v_pos
  have mn : Measurable fun y : m → ℝ => (taping (S := S) (A := A) (m := m)).note l s a y :=
    (taping (S := S) (A := A) (m := m)).note_meas.comp (f := fun y => ((l, (s, a)), y)) (measurable_const.prodMk measurable_id)
  have ms : Measurable fun y : m → ℝ => surplus G prior μ W ϑ ((taping (S := S) (A := A) (m := m)).note l s a y) := (surplus_meas hμ W ϑ).comp mn
  rw [truth_lintegral s a ms.exp.ennreal_ofReal]
  set b := replay G prior ϑ l.1 l.2 with hb
  have e : ∀ y, surplus G prior μ W ϑ ((taping (S := S) (A := A) (m := m)).note l s a y) = surplus G prior μ W ϑ l
      + (far (write hv (G.φ (ϑ, s) a) y b) (W ϑ) - far b (W ϑ) - Fintype.card m * Real.log (1 + G.φ (ϑ, s) a ⬝ᵥ b.1.1 *ᵥ G.φ (ϑ, s) a / G.v)
        - 2 * (∑ j, (μ s a j - G.φ (ϑ, s) a ⬝ᵥ W ϑ j) ^ 2) / G.v) / 4 := fun y => by
    have r1 := replay_snoc (G := G) (prior := prior) ϑ l.1 l.2 s a y
    have r2 := past_snoc (G := G) μ W ϑ l.1 l.2 s a y
    have r3 := logdet_step (φ := G.φ (ϑ, s) a) hv b.1.2
    have r4 : (write hv (G.φ (ϑ, s) a) y b).1.1 = Belief.stepP G.v (G.φ (ϑ, s) a) b.1.1 := rfl
    unfold surplus taping
    dsimp only
    rw [r1, r2, ← hb, r4, ← r3]
    unfold misfit; ring
  have ex0 := (Real.exp_pos (surplus G prior μ W ϑ l)).le
  have c1 := far_exp (φ := G.φ (ϑ, s) a) hv b (W ϑ) (μ s a)
  let F : (m → ℝ) → ℝ≥0∞ := fun y => ENNReal.ofReal (Real.exp ((far (write hv (G.φ (ϑ, s) a) y b) (W ϑ) - far b (W ϑ)
    - Fintype.card m * Real.log (1 + G.φ (ϑ, s) a ⬝ᵥ b.1.1 *ᵥ G.φ (ϑ, s) a / G.v) - 2 * (∑ j, (μ s a j - G.φ (ϑ, s) a ⬝ᵥ W ϑ j) ^ 2) / G.v) / 4))
  have r : ∀ y, ENNReal.ofReal (cloud G.v (μ s a) y) * ENNReal.ofReal (Real.exp (surplus G prior μ W ϑ ((taping (S := S) (A := A) (m := m)).note l s a y))) =
      ENNReal.ofReal (Real.exp (surplus G prior μ W ϑ l)) * (ENNReal.ofReal (cloud G.v (μ s a) y) * F y) := fun y => by
    rw [e, Real.exp_add, ENNReal.ofReal_mul ex0]; simp only [F]; ring
  simp only [r]
  rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  exact (mul_le_mul_right c1 _).trans (by rw [mul_one])

end Replay

section Rehearse

attribute [local irreducible] misfit lesson trail

variable {S A Θ k m : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m]
  [Nonempty k] [Countable Θ] [MeasurableSingletonClass Θ] [Finite A] [Nonempty A]
  {τ : Task S A (m → ℝ)} {H : ℕ} {s0 : S} {C κ ℓ : ℝ} {E : Rounds τ H s0 C} {G : Setup (Θ × S) A k m} {hκ : 0 ≤ κ} {prior : Θ → Core k m}
  {μ : S → A → m → ℝ} {hμ : Measurable fun p : S × A => μ p.1 p.2}

/-- Before the life: the network `ϑ0`, its prior, and an empty tape. -/
abbrev opening (prior : Θ → Core k m) (ϑ0 : Θ) (f0 : ℕ → (S × A) × (m → ℝ)) : LBel k m Θ (Tape S A m) := (prior ϑ0, (ϑ0, (0, f0)))

/-- The memory is what replaying the stored life through the network in use gives. -/
def exact' (G : Setup (Θ × S) A k m) (prior : Θ → Core k m) (z : LBel k m Θ (Tape S A m)) : Prop := z.1 = replay G prior z.2.1 z.2.2.1 z.2.2.2

lemma exact_write (z : LBel k m Θ (Tape S A m)) (s : S) (a : A) (y : m → ℝ) (h : exact' G prior z) :
    exact' G prior ((learnMemo G κ hκ taping).upd z s a y) := by
  change write G.v_pos (G.φ (z.2.1, s) a) y z.1 = replay G prior z.2.1 (z.2.2.1 + 1) (Function.update z.2.2.2 z.2.2.1 ((s, a), y))
  rw [replay_snoc, ← show z.1 = _ from h]

lemma exact_next (pick : LBel k m Θ (Tape S A m) → Θ) (x : Full S (LBel k m Θ (Tape S A m))) (a : A) (y : m → ℝ) (h : exact' G prior x.2.1) :
    exact' G prior (next τ (learnMemo G κ hκ taping) (rehearse G prior pick) H x a y).2.1 := by
  rw [next_live']; split_ifs
  · rfl
  · exact exact_write _ _ _ _ h

/-- What a network owes when it comes into use: how far its readout is from its prior, twice its squared misfit over the whole stored life, over
`v`, and four times its description length `log (1 / w ϑ)`. -/
noncomputable def debt (G : Setup (Θ × S) A k m) (prior : Θ → Core k m) (μ : S → A → m → ℝ) (W : Θ → m → k → ℝ) (w : Θ → ℝ)
    (z : LBel k m Θ (Tape S A m)) : ℝ :=
  far (prior z.2.1) (W z.2.1) + 2 * past G μ W z.2.1 z.2.2.1 z.2.2.2 / G.v + 4 * Real.log (1 / w z.2.1)

lemma debt_meas (hμ : Measurable fun p : S × A => μ p.1 p.2) (W : Θ → m → k → ℝ) (w : Θ → ℝ) : Measurable (debt G prior μ W w) := by
  have h1 : Measurable fun z : LBel k m Θ (Tape S A m) => far (prior z.2.1) (W z.2.1) :=
    (measurable_of_countable fun ϑ => far (prior ϑ) (W ϑ)).comp measurable_snd.fst
  have h2 : Measurable fun z : LBel k m Θ (Tape S A m) => Real.log (1 / w z.2.1) :=
    (measurable_of_countable fun ϑ => Real.log (1 / w ϑ)).comp measurable_snd.fst
  have h3 : Measurable fun p : Θ × Tape S A m => past G μ W p.1 p.2.1 p.2.2 := measurable_from_prod_countable_right fun ϑ => past_meas (G := G) hμ W ϑ
  have h4 : Measurable fun z : LBel k m Θ (Tape S A m) => past G μ W z.2.1 z.2.2.1 z.2.2.2 := h3.comp measurable_snd
  exact (h1.add ((h4.const_mul 2).div_const _)).add (h2.const_mul 4)

/-- `debt`, summed over episode starts, in the mean over the agent's life. -/
noncomputable def debts (tr : LBel k m Θ (Tape S A m) → LBel k m Θ (Tape S A m)) (c : Claims τ (learnMemo G κ hκ taping) E)
    (hμ : Measurable fun p : S × A => μ p.1 p.2) (prior : Θ → Core k m) (W : Θ → m → k → ℝ) (w : Θ → ℝ) (n : ℕ)
    (x0 : Full S (LBel k m Θ (Tape S A m))) : ℝ≥0∞ :=
  walk tr c (truth G.v G.v_pos μ hμ) (dawn H fun z => ENNReal.ofReal (debt G prior μ W w z)) n x0

/-- **The memory of a network that was chosen by looking at the data.** The trainer may pick any network, by any rule, from the whole stored life:
the very noise the memory is rebuilt from. The rebuilt memory is then still close to the readout of that network, up to what the network owes
and `m` times the room `R`. `w` is any weighting of the networks fixed before the life, of total at most one. -/
theorem replay_errs (hH : 0 < H) {pick : LBel k m Θ (Tape S A m) → Θ} (hp : Measurable pick) (c : Claims τ (learnMemo G κ hκ taping) E)
    (hμ : Measurable fun p : S × A => μ p.1 p.2) (W : Θ → m → k → ℝ) {w : Θ → ℝ} (w0 : ∀ ϑ, 0 < w ϑ) (w1 : ∑' ϑ, ENNReal.ofReal (w ϑ) ≤ 1)
    {R : ℝ} {ok : ℕ → LBel k m Θ (Tape S A m) → Prop}
    (k1 : ∀ n z s a y, ok (n + 1) z → ok n ((learnMemo G κ hκ taping).upd z s a y)) (k2 : ∀ n z, ok n z → ok n (rehearse G prior pick z))
    (hR : ∀ n z, ok n z → exact' G prior z ∧ Real.log (prior z.2.1).1.1.det - size z ≤ R)
    (ϑ0 : Θ) (f0 : ℕ → (S × A) × (m → ℝ)) (N : ℕ) (h0 : ok (N * H) (opening prior ϑ0 f0)) :
    errs (rehearse G prior pick) c hμ W (N * H) (s0, opening prior ϑ0 f0, opening prior ϑ0 f0, H) ≤
      N * ENNReal.ofReal (Fintype.card m * R)
        + debts (rehearse G prior pick) c hμ prior W w (N * H) (s0, opening prior ϑ0 f0, opening prior ϑ0 f0, H) := by
  have hv := G.v_pos
  set T := truth G.v G.v_pos μ hμ with hT
  set z0 : LBel k m Θ (Tape S A m) := opening prior ϑ0 f0
  have htr : Measurable (rehearse G prior pick) := rehearse_meas hp
  have hW : Measurable W := measurable_of_countable W
  -- the mixture over networks
  let Ψ : LBel k m Θ (Tape S A m) → ℝ≥0∞ := fun z => ∑' ϑ, ENNReal.ofReal (w ϑ) * ENNReal.ofReal (Real.exp (surplus G prior μ W ϑ z.2.2))
  have sm : ∀ ϑ, Measurable fun z : LBel k m Θ (Tape S A m) => ENNReal.ofReal (Real.exp (surplus G prior μ W ϑ z.2.2)) := fun ϑ => by
    have t := surplus_meas (G := G) (prior := prior) hμ W ϑ
    have t2 : Measurable fun z : LBel k m Θ (Tape S A m) => surplus G prior μ W ϑ z.2.2 := t.comp measurable_snd.snd
    exact t2.exp.ennreal_ofReal
  have mΨ : Measurable Ψ := Measurable.tsum fun ϑ => (sm ϑ).const_mul _
  have step : ∀ x : Full S (LBel k m Θ (Tape S A m)), ∫⁻ y, Ψ ((learnMemo G κ hκ taping).upd x.2.1 x.1 (c.play x) y) ∂(T (x.1, c.play x)) ≤ Ψ x.2.1 + 0 := fun x => by
    rw [add_zero]
    have mu : ∀ ϑ, Measurable fun y => ENNReal.ofReal (Real.exp (surplus G prior μ W ϑ ((learnMemo G κ hκ taping).upd x.2.1 x.1 (c.play x) y).2.2)) :=
      fun ϑ => (sm ϑ).comp (upd_meas' (M := learnMemo G κ hκ taping) x.2.1 x.1 (c.play x))
    simp only [Ψ]
    rw [lintegral_tsum fun ϑ => ((mu ϑ).const_mul _).aemeasurable]
    refine tsum_le_tsum fun ϑ => ?_
    rw [lintegral_const_mul _ (mu ϑ)]
    exact mul_le_mul_right (surplus_step (G := G) (prior := prior) hμ W ϑ x.2.1.2.2 x.1 (c.play x)) _
  have dΨ := drift_sum (s0 := s0) (E := E) (H := H) (r := fun _ => 0) c T htr mΨ measurable_const (w := fun _ => 0) measurable_const step (fun z => by rw [add_zero]; exact le_rfl)
    (N * H) (s0, z0, z0, H)
  have z1 : ∀ x : Full S (LBel k m Θ (Tape S A m)), (0 : ℝ≥0∞) + dusk c T (fun _ => 0) x = 0 := fun x => by simp [dusk]
  simp only [z1] at dΨ
  rw [walk_zero, add_zero, starts_eq hH] at dΨ
  have Ψ0 : Ψ z0 ≤ 1 := by
    refine le_trans (le_of_eq ?_) w1
    refine tsum_congr fun ϑ => ?_
    have : surplus G prior μ W ϑ (0, f0) = 0 := by unfold surplus replay past; simp
    change _ * ENNReal.ofReal (Real.exp (surplus G prior μ W ϑ (0, f0))) = _
    rw [this]; simp
  -- start by start
  have pt : ∀ n (x : Full S (LBel k m Θ (Tape S A m))), ok n x.2.1 →
      dawn H (fun z => ENNReal.ofReal (gap W z)) x + 4 * dawn H (fun _ => 1) x ≤
        dawn H (fun z => ENNReal.ofReal (Fintype.card m * R)) x + dawn H (fun z => ENNReal.ofReal (debt G prior μ W w z)) x + 4 * dawn H Ψ x := fun n x hx => by
    unfold dawn
    split_ifs with hc
    · set z := x.2.1
      set ϑ := z.2.1 with hϑ
      obtain ⟨ex, hs⟩ := hR n z hx
      have ex : z.1 = replay G prior ϑ z.2.2.1 z.2.2.2 := ex
      have wp := w0 ϑ
      have g : gap W z = far (replay G prior ϑ z.2.2.1 z.2.2.2) (W ϑ) := by rw [gap_eq, ← ex]; rfl
      have sz : size z = Real.log (replay G prior ϑ z.2.2.1 z.2.2.2).1.1.det := by unfold size; rw [← ex]
      set Y := surplus G prior μ W ϑ z.2.2 with hY
      have eY : gap W z = 4 * Y + far (prior ϑ) (W ϑ) + Fintype.card m * (Real.log (prior ϑ).1.1.det - size z) + 2 * past G μ W ϑ z.2.2.1 z.2.2.2 / G.v := by
        rw [g, sz, hY]; unfold surplus; ring
      have h1 := Real.add_one_le_exp (Y + Real.log (w ϑ))
      rw [Real.exp_add, Real.exp_log wp] at h1
      have h2 := mul_le_mul_of_nonneg_left hs (Nat.cast_nonneg (α := ℝ) (Fintype.card m))
      have h3 : Real.log (1 / w ϑ) = -Real.log (w ϑ) := by rw [one_div, Real.log_inv]
      have h4 : gap W z + 4 ≤ (Fintype.card m * R + debt G prior μ W w z) + 4 * (w ϑ * Real.exp Y) := by
        rw [eY]; unfold debt; rw [← hϑ, h3]; linarith
      have h5 : ENNReal.ofReal (w ϑ) * ENNReal.ofReal (Real.exp Y) ≤ Ψ z :=
        le_tsum (f := fun ϑ => ENNReal.ofReal (w ϑ) * ENNReal.ofReal (Real.exp (surplus G prior μ W ϑ z.2.2))) ϑ
      calc ENNReal.ofReal (gap W z) + 4 * 1 = ENNReal.ofReal (gap W z + 4) := by
            rw [ENNReal.ofReal_add (gap_nonneg W z) (by norm_num)]; simp
        _ ≤ ENNReal.ofReal ((Fintype.card m * R + debt G prior μ W w z) + 4 * (w ϑ * Real.exp Y)) := ENNReal.ofReal_le_ofReal h4
        _ ≤ ENNReal.ofReal (Fintype.card m * R + debt G prior μ W w z) + ENNReal.ofReal (4 * (w ϑ * Real.exp Y)) := ENNReal.ofReal_add_le
        _ ≤ (ENNReal.ofReal (Fintype.card m * R) + ENNReal.ofReal (debt G prior μ W w z)) + 4 * Ψ z := by
            refine add_le_add ENNReal.ofReal_add_le ?_
            rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_mul wp.le]
            refine le_trans (mul_le_mul_right h5 _) (le_of_eq ?_)
            norm_num
    · simp
  have mg : Measurable fun z : LBel k m Θ (Tape S A m) => ENNReal.ofReal (gap W z) := (gap_meas hW).ennreal_ofReal
  have md : Measurable fun z : LBel k m Θ (Tape S A m) => ENNReal.ofReal (debt G prior μ W w z) := (debt_meas hμ W w).ennreal_ofReal
  have one : Measurable fun _ : LBel k m Θ (Tape S A m) => (1 : ℝ≥0∞) := measurable_const
  have cR : Measurable fun _ : LBel k m Θ (Tape S A m) => ENNReal.ofReal (Fintype.card m * R) := measurable_const
  have d1 := dawn_meas (S := S) mg H
  have d2 := dawn_meas (S := S) md H
  have d3 := dawn_meas (S := S) one H
  have d4 := dawn_meas (S := S) cR H
  have d5 := dawn_meas (S := S) mΨ H
  have total := walk_mono_on (τ := τ) (E := E) (H := H) c T (tr := rehearse G prior pick) (inv := fun n x => ok n x.2.1) (fun n x y hx => by
    rw [next_live']; split_ifs
    · exact k2 _ _ (k1 _ _ _ _ _ hx)
    · exact k1 _ _ _ _ _ hx) (fun n x hx => pt (n + 1) x hx) (N * H) (s0, z0, z0, H) h0
  rw [walk_add htr c T d1 (d3.const_mul _), walk_mul htr c T d3] at total
  have d42 : Measurable fun x : Full S (LBel k m Θ (Tape S A m)) => dawn H (fun z => ENNReal.ofReal (Fintype.card m * R)) x
      + dawn H (fun z => ENNReal.ofReal (debt G prior μ W w z)) x := d4.add d2
  rw [walk_add htr c T d42 (d5.const_mul _), walk_add htr c T d4 d2, walk_mul htr c T d5] at total
  have n1 : walk (rehearse G prior pick) c T (dawn H fun _ => 1) (N * H) (s0, z0, z0, H) = N := by
    rw [walk_dawn c htr hH one rfl]; simp
  have n2 : walk (rehearse G prior pick) c T (dawn H fun _ => ENNReal.ofReal (Fintype.card m * R)) (N * H) (s0, z0, z0, H) = N * ENNReal.ofReal (Fintype.card m * R) := by
    rw [walk_dawn c htr hH cR rfl]; simp
  rw [n1, n2] at total
  have last : 4 * walk (rehearse G prior pick) c T (dawn H Ψ) (N * H) (s0, z0, z0, H) ≤ 4 * N := by
    refine mul_le_mul_right (dΨ.trans ?_) _
    exact (mul_le_mul_right Ψ0 _).trans (by rw [mul_one])
  exact ENNReal.le_of_add_le_add_right (by finiteness) (total.trans (add_le_add le_rfl last))

end Rehearse

/-! ### 16. Exact critics, best plans, and the rates -/

section Greedy

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z] [Finite A] [Nonempty A]
  {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C : ℝ} {E : Rounds τ H s0 C}

/-- A critic without error, whose actor takes a best action for the critic's own target. There is one for every memory. -/
def Sharp (c : Critic τ M E) : Prop := (∀ x, c.err x = 0) ∧ ∀ z h s a, target τ M c.V z h s a ≤ target τ M c.V z h s (c.act z h s)

theorem exists_sharp [MeasurableSingletonClass A] (M : Memo S A Y Z) (E : Rounds τ H s0 C) (hC : 0 ≤ C) (hcap : ∀ h, Measurable (E.cap h)) :
    ∃ c : Critic τ M E, Sharp c := by
  obtain ⟨c, hc⟩ := exact_critic M E hC hcap
  have tm := fun h => target_meas (τ := τ) (M := M) c.V c.V_meas h
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun h (p : Z × S) a => target τ M c.V p.1 h p.2 a) fun h a =>
    (tm h).comp (f := fun p : Z × S => (p.1, (p.2, a))) (measurable_fst.prodMk (measurable_snd.prodMk measurable_const))
  refine ⟨{ c with act := fun z h s => g h (z, s), act_meas := fun h => hg.meas h }, fun x => ?_, fun z h s a => hg.le h (z, s) a⟩
  have h1 := hc x
  have o0 := (over_mem c.toClaims hC x.2.2.1 (x.2.2.2 - 1) x.1).1
  have u0 := c.under_nonneg x.2.2.1
  have u1 : c.under x.2.2.1 = 0 := by unfold Claims.err at h1; linarith
  have o1 : c.over x.2.2.1 (x.2.2.2 - 1) x.1 = 0 := by unfold Claims.err at h1; linarith
  have o2 : c.V x.2.2.1 (x.2.2.2 - 1 + 1) x.1 - target τ M c.V x.2.2.1 (x.2.2.2 - 1) x.1 (c.act x.2.2.1 (x.2.2.2 - 1) x.1) ≤ 0 := by
    rw [← o1]; exact le_max_right _ _
  unfold Claims.err Claims.over
  dsimp only
  rw [u1, max_eq_left (by have := hg.le (x.2.2.2 - 1) (x.2.2.1, x.1) (c.act x.2.2.1 (x.2.2.2 - 1) x.1); dsimp only at this; linarith)]
  ring

lemma short_zero {g : ℕ → S → A} (hC : 0 ≤ C) (c : Critic τ M E) (hc : ∀ x, c.err x = 0) (z : Z) : ∀ h s, E.on h s → c.short g z h s = 0
  | 0, _, _ => rfl
  | h + 1, s, hs => by
    have h1 := hc (s, z, z, 0)
    have o0 := (over_mem c.toClaims hC z (0 - 1) s).1
    have u0 := c.under_nonneg z
    have u1 : c.under z = 0 := by unfold Claims.err at h1; dsimp only at h1; linarith
    have l := c.low z (g h s) hs
    rw [u1, add_zero] at l
    rw [Claims.short, Claims.miss, max_eq_left (by have := min_le_right C (min (E.cap (h + 1) s) (target τ M c.V z h s (g h s))); linarith)]
    simp [short_zero hC c hc z h _ (E.step _ _ hs)]

/-- One plan `g`, a best one in the true world, earns per episode at least what any policy, dependent on the past or not, does. -/
lemma best_plan [MeasurableSingletonClass A] (T : Kernel (S × A) Y) [IsMarkovKernel T] (E : Rounds τ H s0 C) : ∃ g : ℕ → S → A, (∀ h, Measurable (g h)) ∧
    ∀ (N : ℕ) (π : Policy A (ℝ × Y)), (real τ T).ret s0 π Prod.fst 1 (N * H) ≤ N * worth τ T g H s0 := by
  obtain ⟨g, hg, e⟩ := exists_best_plan (τ := τ) (T := T)
  exact ⟨g, hg, fun N π => by rw [e]; exact ret_le_episodes E N π⟩

end Greedy

section Rates

attribute [local irreducible] misfit lesson trail gap

variable {S A Θ Λ k m : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] [MeasurableSpace Λ] [Fintype k] [DecidableEq k]
  [Fintype m] [DecidableEq m] [Nonempty k] [Finite A] [Nonempty A]
  {τ : Task S A (m → ℝ)} {H : ℕ} {s0 : S} {C κ ℓ : ℝ} {E : Rounds τ H s0 C} {G : Setup (Θ × S) A k m} {hκ : 0 ≤ κ} {Q : Notes S A (m → ℝ) Λ}
  {μ : S → A → m → ℝ} {hμ : Measurable fun p : S × A => μ p.1 p.2}

/-- A critic without error slips nowhere. -/
lemma slips_zero (hC : 0 ≤ C) {tr : LBel k m Θ Λ → LBel k m Θ Λ} (c : Critic τ (learnMemo G κ hκ Q) E) (hc : ∀ x, c.err x = 0)
    (hμ : Measurable fun p : S × A => μ p.1 p.2) (g : ℕ → S → A) (n : ℕ) (x0 : Full S (LBel k m Θ Λ)) : slips tr c.toClaims hμ g n x0 = 0 := by
  have e1 : (fun x : Full S (LBel k m Θ Λ) => ENNReal.ofReal (2 * c.over x.2.2.1 (x.2.2.2 - 1) x.1)) = fun _ => 0 := by
    funext x
    have h1 := hc x
    have u0 := c.under_nonneg x.2.2.1
    unfold Claims.err at h1
    exact ENNReal.ofReal_eq_zero.2 (by linarith)
  have e2 : (dawn (S := S) H fun z : LBel k m Θ Λ => ENNReal.ofReal (c.short g z H s0)) = fun _ => 0 := by
    funext x; unfold dawn; split_ifs
    · dsimp only; rw [short_zero hC c hc _ _ _ E.start]; simp
    · rfl
  unfold slips
  rw [e1, e2, walk_zero, add_zero]

/-- **(a) Features that stay as they are, and do not fit.** `D` bounds the squared misfit on the agent's own path and on the path of `g`, summed
over the life. `t` bounds the total precision, `W` is the readout one likes best, and the critic is exact. -/
theorem misfit_rate {β J L t θ D : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hθ : 0 < θ)
    (hcap : ∀ h, Measurable (E.cap h)) (hL0 : 0 ≤ L) (hL : ∀ x a, G.φ x a ⬝ᵥ G.φ x a ≤ L)
    (c : Critic τ (learnMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) (hc : ∀ x, c.err x = 0)
    (hμ : Measurable fun p : S × A => μ p.1 p.2) {W : Θ → m → k → ℝ} (hW : Measurable W) {g : ℕ → S → A} (hg : ∀ h, Measurable (g h))
    (z0 : LBel k m Θ Λ) (hz : (z0.1.1.1)⁻¹.trace + (N * H : ℕ) * (L / G.v) ≤ t) (D0 : 0 ≤ D)
    (hD : own id c.toClaims hμ W (N * H) (s0, z0, z0, H) + plan id c.toClaims hμ W g (N * H) (s0, z0, z0, H) ≤ ENNReal.ofReal D)
    (hJV : size z0 + depth k t ≤ J) (hβJ : (1 + θ) * (gap W z0 + Fintype.card m * J + D / G.v) ≤ β) :
    N * worth τ (truth G.v G.v_pos μ hμ) g H s0 -
        (real τ (truth G.v G.v_pos μ hμ)).ret s0 (agent c.toClaims measurable_id (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + C * √(16 / 3 * (1 + θ⁻¹) * (N * D / G.v)) := by
  have hup : ∀ z : LBel k m Θ Λ, ((id z).1.1.1 - z.1.1.1).PosSemidef := fun z => by
    rw [show (id z).1.1.1 - z.1.1.1 = 0 from sub_self _]; exact PosSemidef.zero
  have e : ∀ f : LBel k m Θ Λ → ℝ, walk (E := E) id c.toClaims (truth G.v G.v_pos μ hμ)
      (dusk c.toClaims (truth G.v G.v_pos μ hμ) fun z => ENNReal.ofReal (f (id z) - f z)) (N * H) (s0, z0, z0, H) = 0 := fun f => by
    have : (dusk c.toClaims (truth G.v G.v_pos μ hμ) fun z => ENNReal.ofReal (f (id z) - f z)) = fun _ => 0 := by
      funext x; unfold dusk; simp
    rw [this, walk_zero]
  have h := learned_rate (V := 0) (U := 0) (X := 0) hC hℓ hβ hJ hN hH hθ hcap measurable_id (growing hL0 hL hup t) c.toClaims hμ hW hg z0 hz le_rfl le_rfl D0 le_rfl
    (by rw [swell, e]; exact zero_le) (by rw [jolt, e]; exact zero_le) hD (by rw [slips_zero hC.le c hc]; exact zero_le) (by linarith) (by linarith)
  linarith

variable [Countable Θ] [MeasurableSingletonClass Θ] {prior : Θ → Core k m}

omit [MeasurableSpace S] [MeasurableSpace A] [Finite A] [Nonempty A] [Countable Θ] [MeasurableSingletonClass Θ] [MeasurableSpace Θ] in
lemma replay_trace [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] {G : Setup (Θ × S) A k m} {L t0 : ℝ} (hL : ∀ x a, G.φ x a ⬝ᵥ G.φ x a ≤ L)
    (ht : ∀ ϑ, ((prior ϑ).1.1)⁻¹.trace ≤ t0) (ϑ : Θ) (f : ℕ → (S × A) × (m → ℝ)) : ∀ n : ℕ, ((replay G prior ϑ n f).1.1)⁻¹.trace ≤ t0 + n * (L / G.v)
  | 0 => by simpa [replay] using ht ϑ
  | n + 1 => by
    have e := trace_step (φ := G.φ (ϑ, (f n).1.1) (f n).1.2) G.v_pos (replay G prior ϑ n f).1.2
    change (Belief.stepP G.v (G.φ (ϑ, (f n).1.1) (f n).1.2) (replay G prior ϑ n f).1.1)⁻¹.trace ≤ _
    rw [e]
    have := div_le_div_of_nonneg_right (hL (ϑ, (f n).1.1) (f n).1.2) G.v_pos.le
    have := replay_trace hL ht ϑ f n
    push_cast; linarith

/-- Replaying a stored life through bounded features keeps `log det P` above its floor, whatever networks are picked. -/
noncomputable def rehearsing {L t0 : ℝ} (hL0 : 0 ≤ L) (hL : ∀ x a, G.φ x a ⬝ᵥ G.φ x a ≤ L) (ht : ∀ ϑ, ((prior ϑ).1.1)⁻¹.trace ≤ t0)
    (pick : LBel k m Θ (Tape S A m) → Θ) (t : ℝ) : Floor G taping (rehearse G prior pick) (depth k t) where
  ok n z := exact' G prior z ∧ t0 + (z.2.2.1 + n) * (L / G.v) ≤ t
  write {n z} s a y h := ⟨exact_write z s a y h.1, by
    change t0 + (((z.2.2.1 + 1 : ℕ) : ℝ) + n) * (L / G.v) ≤ t
    have := h.2; push_cast at this ⊢; linarith⟩
  swap {n z} h := ⟨rfl, h.2⟩
  low {n z} h := low_of_trace z (by
    rw [show z.1 = _ from h.1]
    have h1 := replay_trace hL ht z.2.1 z.2.2.2 z.2.2.1
    have h2 : 0 ≤ (n : ℝ) * (L / G.v) := mul_nonneg (Nat.cast_nonneg n) (div_nonneg hL0 G.v_pos.le)
    have := h.2; linarith)

/-- **(b) Features that a network learns from the life itself.** After every episode the trainer picks any network, by any rule, from the whole stored
life, and rebuilds the memory by replaying that life. The network may be fitted to the very noise it is judged on. `R` bounds the room any network's
prior leaves; `V` the rises of `log det P` at the swaps, summed; `P` the mean per episode of `debt`; `D` the squared misfit on the agent's own path
and on the path of `g`, each step judged by the network in use. -/
theorem replay_rate {β J L t0 t θ R V P D X : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hθ : 0 < θ)
    (hcap : ∀ h, Measurable (E.cap h)) (hL0 : 0 ≤ L) (hL : ∀ x a, G.φ x a ⬝ᵥ G.φ x a ≤ L) (ht : ∀ ϑ, ((prior ϑ).1.1)⁻¹.trace ≤ t0)
    (hT : t0 + (N * H : ℕ) * (L / G.v) ≤ t) {pick : LBel k m Θ (Tape S A m) → Θ} (hp : Measurable pick)
    (c : Claims τ (learnMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le taping) E) (hμ : Measurable fun p : S × A => μ p.1 p.2)
    (W : Θ → m → k → ℝ) {w : Θ → ℝ} (w0 : ∀ ϑ, 0 < w ϑ) (w1 : ∑' ϑ, ENNReal.ofReal (w ϑ) ≤ 1)
    {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) (ϑ0 : Θ) (f0 : ℕ → (S × A) × (m → ℝ))
    (V0 : 0 ≤ V) (P0 : 0 ≤ P) (D0 : 0 ≤ D) (X0 : 0 ≤ X)
    (hR : ∀ ϑ, Real.log (prior ϑ).1.1.det + depth k t ≤ R)
    (hV : swell (rehearse G prior pick) c hμ (N * H) (s0, opening prior ϑ0 f0, opening prior ϑ0 f0, H) ≤ ENNReal.ofReal V)
    (hP : debts (rehearse G prior pick) c hμ prior W w (N * H) (s0, opening prior ϑ0 f0, opening prior ϑ0 f0, H) ≤ ENNReal.ofReal (N * P))
    (hD : own (rehearse G prior pick) c hμ W (N * H) (s0, opening prior ϑ0 f0, opening prior ϑ0 f0, H)
      + plan (rehearse G prior pick) c hμ W g (N * H) (s0, opening prior ϑ0 f0, opening prior ϑ0 f0, H) ≤ ENNReal.ofReal D)
    (hX : slips (rehearse G prior pick) c hμ g (N * H) (s0, opening prior ϑ0 f0, opening prior ϑ0 f0, H) ≤ ENNReal.ofReal X)
    (hJV : R + V ≤ J) (hβP : (1 + θ) * (Fintype.card m * R + P) ≤ β) :
    N * worth τ (truth G.v G.v_pos μ hμ) g H s0 -
        (real τ (truth G.v G.v_pos μ hμ)).ret s0 (agent (tr := rehearse G prior pick) c (rehearse_meas hp) (s0, opening prior ϑ0 f0, opening prior ϑ0 f0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + C * √(16 / 3 * (1 + θ⁻¹) * (N * D / G.v)) + X := by
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  let F := rehearsing (G := G) (prior := prior) hL0 hL ht pick t
  have ok0 : F.ok (N * H) (opening prior ϑ0 f0) := ⟨rfl, by change t0 + ((0 : ℕ) + ((N * H : ℕ) : ℝ)) * (L / G.v) ≤ t; simpa using hT⟩
  have l0 := F.low ok0
  have R0 : 0 ≤ R := l0.trans (hR ϑ0)
  have a := replay_errs (s0 := s0) hH hp c hμ W w0 w1 (R := R) (ok := F.ok) (fun n z s a y h => F.write s a y h) (fun n z h => F.swap h) (fun n z h => ⟨h.1, by
    have h1 := F.low h
    have h2 := hR z.2.1
    linarith⟩) ϑ0 f0 N ok0
  have B0 : 0 ≤ Fintype.card m * R + P := by positivity
  refine rate_of hC hℓ hβ hJ hN hH hθ hcap (rehearse_meas hp) c hμ (measurable_of_countable W) hg _ B0 D0 X0 (a.trans ?_) ?_ hD hX hβP
  · refine (add_le_add le_rfl hP).trans (le_of_eq ?_)
    rw [← ENNReal.ofReal_natCast N, ← ENNReal.ofReal_mul n0.le, ← ENNReal.ofReal_add (by positivity) (by positivity)]
    congr 1; ring
  · refine (taught_le (rehearse_meas hp) c hμ F _ _ ok0).trans ((add_le_add le_rfl hV).trans ?_)
    rw [← ENNReal.ofReal_add l0 V0]
    exact ENNReal.ofReal_le_ofReal ((add_le_add_left (hR ϑ0) V).trans hJV)

end Rates

/-! ### 17. How far features may move when the life is replayed -/

section Moved

attribute [local irreducible] misfit lesson trail

variable {S A Θ k m : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m]
  [Nonempty k]
  {τ : Task S A (m → ℝ)} {H : ℕ} {s0 : S} {C κ : ℝ} {E : Rounds τ H s0 C} {G : Setup (Θ × S) A k m} {hκ : 0 ≤ κ} {prior : Θ → Core k m}
  {μ : S → A → m → ℝ}

/-- How far the features of the first `n` stored steps move when `ϑ'` replaces `ϑ`: squared distances, summed. -/
noncomputable def moved (G : Setup (Θ × S) A k m) (ϑ ϑ' : Θ) (n : ℕ) (f : ℕ → (S × A) × (m → ℝ)) : ℝ :=
  ∑ i ∈ Finset.range n, (G.φ (ϑ', (f i).1.1) (f i).1.2 - G.φ (ϑ, (f i).1.1) (f i).1.2) ⬝ᵥ (G.φ (ϑ', (f i).1.1) (f i).1.2 - G.φ (ϑ, (f i).1.1) (f i).1.2)

omit [Nonempty k] in
/-- The precision after a replay, along `u`: that of the prior, plus the squared features along `u` over `v`. -/
lemma replay_form (ϑ : Θ) (f : ℕ → (S × A) × (m → ℝ)) (u : k → ℝ) : ∀ n, u ⬝ᵥ (replay G prior ϑ n f).1.1⁻¹ *ᵥ u =
    u ⬝ᵥ (prior ϑ).1.1⁻¹ *ᵥ u + (∑ i ∈ Finset.range n, (G.φ (ϑ, (f i).1.1) (f i).1.2 ⬝ᵥ u) ^ 2) / G.v
  | 0 => by simp [replay]
  | n + 1 => by
    have e := Belief.stepP_inv (φ := G.φ (ϑ, (f n).1.1) (f n).1.2) G.v_pos (replay G prior ϑ n f).1.2
    change u ⬝ᵥ (Belief.stepP G.v (G.φ (ϑ, (f n).1.1) (f n).1.2) (replay G prior ϑ n f).1.1)⁻¹ *ᵥ u = _
    have h : ∀ w : k → ℝ, u ⬝ᵥ vecMulVec w w *ᵥ u = (w ⬝ᵥ u) ^ 2 := fun w => by
      rw [vecMulVec_mulVec]; simp only [dotProduct_smul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, dotProduct_comm u w]; ring
    rw [e, add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul, h, replay_form ϑ f u n, Finset.sum_range_succ]
    ring

/-- **Features that move little on the stored life cost little volume.** Both networks start from the same prior, whose precision is at least `r0`. If
the features of the stored steps move by at most `σ² r0 v` in all, `log det P` rises by at most `d log (1 + σ + σ²)`, however long the life. -/
theorem replay_size {ϑ ϑ' : Θ} {n : ℕ} {f : ℕ → (S × A) × (m → ℝ)} {r0 σ : ℝ} (h0 : (prior ϑ').1.1 = (prior ϑ).1.1) (hσ : 0 < σ)
    (hr : ∀ u : k → ℝ, r0 * (u ⬝ᵥ u) ≤ u ⬝ᵥ (prior ϑ).1.1⁻¹ *ᵥ u) (hm : moved G ϑ ϑ' n f ≤ σ ^ 2 * r0 * G.v) :
    Real.log (replay G prior ϑ' n f).1.1.det ≤ Real.log (replay G prior ϑ n f).1.1.det + Fintype.card k * Real.log (1 + σ + σ ^ 2) := by
  have hv := G.v_pos
  set P := (replay G prior ϑ n f).1.1 with hP
  set P' := (replay G prior ϑ' n f).1.1 with hP'
  have pP : P.PosDef := (replay G prior ϑ n f).1.2
  have pP' : P'.PosDef := (replay G prior ϑ' n f).1.2
  have key : ((1 + σ + σ ^ 2) • P'⁻¹ - P⁻¹).PosSemidef := by
    refine PosSemidef.of_dotProduct_mulVec_nonneg ((pP'.inv.posSemidef.smul (show 0 ≤ 1 + σ + σ ^ 2 by positivity)).isHermitian.sub pP.inv.isHermitian) fun u => ?_
    rw [star_trivial, sub_mulVec, smul_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul, hP, hP', replay_form, replay_form, h0]
    set q := u ⬝ᵥ (prior ϑ).1.1⁻¹ *ᵥ u
    set a : ℕ → ℝ := fun i => G.φ (ϑ, (f i).1.1) (f i).1.2 ⬝ᵥ u
    set b : ℕ → ℝ := fun i => G.φ (ϑ', (f i).1.1) (f i).1.2 ⬝ᵥ u
    have uu : 0 ≤ u ⬝ᵥ u := Finset.sum_nonneg fun i _ => mul_self_nonneg _
    have hab : ∑ i ∈ Finset.range n, (b i - a i) ^ 2 ≤ moved G ϑ ϑ' n f * (u ⬝ᵥ u) := by
      rw [moved, Finset.sum_mul]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [← sub_dotProduct]
      have := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (G.φ (ϑ', (f i).1.1) (f i).1.2 - G.φ (ϑ, (f i).1.1) (f i).1.2) u
      simpa [dotProduct, sq] using this
    have h1 : ∑ i ∈ Finset.range n, (b i - a i) ^ 2 ≤ σ ^ 2 * q * G.v :=
      hab.trans ((mul_le_mul_of_nonneg_right hm uu).trans (by have := mul_le_mul_of_nonneg_left (hr u) (show 0 ≤ σ ^ 2 * G.v by positivity); linarith))
    have h2 : ∑ i ∈ Finset.range n, a i ^ 2 ≤ (1 + σ) * ∑ i ∈ Finset.range n, b i ^ 2 + (1 + σ⁻¹) * ∑ i ∈ Finset.range n, (b i - a i) ^ 2 := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      have : (1 + σ) * b i ^ 2 + (1 + σ⁻¹) * (b i - a i) ^ 2 - a i ^ 2 = σ⁻¹ * (σ * b i + (b i - a i)) ^ 2 := by field_simp; ring
      have : 0 ≤ σ⁻¹ * (σ * b i + (b i - a i)) ^ 2 := by positivity
      linarith
    have h3 : (1 + σ⁻¹) * ∑ i ∈ Finset.range n, (b i - a i) ^ 2 ≤ (σ + σ ^ 2) * q * G.v := by
      refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans (le_of_eq ?_); field_simp; ring
    have hb : 0 ≤ ∑ i ∈ Finset.range n, b i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
    have h4 : (∑ i ∈ Finset.range n, a i ^ 2) / G.v ≤ (1 + σ + σ ^ 2) * ((∑ i ∈ Finset.range n, b i ^ 2) / G.v) + (σ + σ ^ 2) * q := by
      rw [div_le_iff₀ hv]
      have e : ((1 + σ + σ ^ 2) * ((∑ i ∈ Finset.range n, b i ^ 2) / G.v) + (σ + σ ^ 2) * q) * G.v =
        (1 + σ + σ ^ 2) * ∑ i ∈ Finset.range n, b i ^ 2 + (σ + σ ^ 2) * q * G.v := by field_simp
      rw [e]
      have := mul_nonneg (sq_nonneg σ) hb
      linarith
    linarith
  have h := size_rel pP'.inv pP.inv key
  rw [det_nonsing_inv, det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv, Real.log_inv] at h
  linarith

variable [Finite A] [Nonempty A] [Countable Θ] [MeasurableSingletonClass Θ]

/-- **What a trainer that replays may change.** If at every swap the features of the stored life move by at most `σ² r0 v` in all, squared and summed,
the rises of `log det P` add up to at most `N d log (1 + σ + σ²)`, which is less than `2 N d σ`. This is the `V` of `replay_rate`. -/
theorem swell_replay (hH : 0 < H) {pick : LBel k m Θ (Tape S A m) → Θ} (c : Claims τ (learnMemo G κ hκ taping) E)
    (hμ : Measurable fun p : S × A => μ p.1 p.2) {r0 σ : ℝ} (h0 : ∀ ϑ ϑ', (prior ϑ').1.1 = (prior ϑ).1.1) (hσ : 0 < σ)
    (hr : ∀ ϑ (u : k → ℝ), r0 * (u ⬝ᵥ u) ≤ u ⬝ᵥ (prior ϑ).1.1⁻¹ *ᵥ u)
    (hm : ∀ z, moved G z.2.1 (pick z) z.2.2.1 z.2.2.2 ≤ σ ^ 2 * r0 * G.v) (ϑ0 : Θ) (f0 : ℕ → (S × A) × (m → ℝ)) (N : ℕ) :
    swell (rehearse G prior pick) c hμ (N * H) (s0, opening prior ϑ0 f0, opening prior ϑ0 f0, H) ≤
      ENNReal.ofReal (N * (Fintype.card k * Real.log (1 + σ + σ ^ 2))) ∧
    Real.log (1 + σ + σ ^ 2) < 2 * σ := by
  constructor
  · have h := dusk_le (H := H) (s0 := s0) c (truth G.v G.v_pos μ hμ) (tr := rehearse G prior pick) (ok := fun _ z => exact' G prior z)
      (r := fun z => ENNReal.ofReal (size (rehearse G prior pick z) - size z)) (b := ENNReal.ofReal (Fintype.card k * Real.log (1 + σ + σ ^ 2)))
      (fun n z s a y h => exact_write z s a y h) (fun n z _ => rfl) (fun n z hz => by
        refine ENNReal.ofReal_le_ofReal ?_
        have h := replay_size (n := z.2.2.1) (f := z.2.2.2) (h0 z.2.1 (pick z)) hσ (hr z.2.1) (hm z)
        have e : size z = Real.log (replay G prior z.2.1 z.2.2.1 z.2.2.2).1.1.det := by unfold size; rw [← show z.1 = _ from hz]
        rw [e]; change Real.log (replay G prior (pick z) z.2.2.1 z.2.2.2).1.1.det - _ ≤ _
        linarith) (N * H) (s0, opening prior ϑ0 f0, opening prior ϑ0 f0, H) rfl
    rw [ends_eq hH] at h
    refine h.trans (le_of_eq ?_)
    rw [ENNReal.ofReal_mul (Nat.cast_nonneg N), ENNReal.ofReal_natCast]
  · have h1 := Real.log_lt_log (show 0 < 1 + σ + σ ^ 2 by positivity) (show 1 + σ + σ ^ 2 < (1 + σ) ^ 2 by nlinarith)
    have h2 := Real.log_le_sub_one_of_pos (show 0 < 1 + σ by positivity)
    rw [Real.log_pow] at h1; push_cast at h1; linarith

end Moved

/-- The bound of the rates in plain numbers, for `ℓ = 1 / 2` and `θ = 1`: `x` is `N β J`, `y` is `N D / v`. -/
lemma plain {C J x y : ℝ} (hC : 0 ≤ C) (hx : 0 ≤ x) (hy : 0 ≤ y) :
    C * (√(12 * slack (1 / 2) * x) + J / (1 / 2)) + C * √(16 / 3 * (1 + 1⁻¹) * y) ≤ C * (3.6 * √x + 2 * J + 3.3 * √y) := by
  have h1 : √(12 * slack (1 / 2) * x) ≤ 3.6 * √x := by
    rw [Real.sqrt_mul' _ hx]
    refine mul_le_mul_of_nonneg_right ((Real.sqrt_le_left (by norm_num)).2 ?_) (Real.sqrt_nonneg _)
    have := slack_half; norm_num at this ⊢; linarith
  have h2 : √(16 / 3 * (1 + 1⁻¹) * y) ≤ 3.3 * √y := by
    rw [Real.sqrt_mul' _ hy]
    exact mul_le_mul_of_nonneg_right ((Real.sqrt_le_left (by norm_num)).2 (by norm_num)) (Real.sqrt_nonneg _)
  rw [← mul_add]
  exact mul_le_mul_of_nonneg_left (by linarith) hC

/-! ### 18. What cannot be left out -/

/-- Cut to `[0, 1]`. -/
def clip01 (x : ℝ) : ℝ := max 0 (min x 1)

lemma clip01_mem (x : ℝ) : 0 ≤ clip01 x ∧ clip01 x ≤ 1 := ⟨le_max_left _ _, max_le zero_le_one (min_le_right _ _)⟩

lemma clip01_meas : Measurable clip01 := measurable_const.max (measurable_id.min measurable_const)

section Bandit

variable {A : Type*} [MeasurableSpace A] [Finite A] [Nonempty A] [MeasurableSingletonClass A]

/-- One pull per episode. It pays half the outcome, cut to `[0, 1]`, plus a known extra `x a` of at most one half. -/
noncomputable def pulls (x : A → ℝ) (hx : ∀ a, 0 ≤ x a ∧ x a ≤ 1 / 2) : Task Unit A (Unit → ℝ) where
  move s _ _ := s
  move_meas := measurable_fst.fst
  pay _ a y := clip01 (y ()) / 2 + x a
  pay_meas := ((clip01_meas.comp ((measurable_pi_apply ()).comp measurable_snd)).div_const 2).add ((measurable_of_finite x).comp measurable_fst.snd)
  pay_nonneg _ a y := by have := (clip01_mem (y ())).1; have := (hx a).1; positivity
  top := 1
  pay_le _ a y := by have := (clip01_mem (y ())).2; have := (hx a).2; linarith

/-- Episodes of one pull, worth at most one. -/
def one_pull (x : A → ℝ) (hx : ∀ a, 0 ≤ x a ∧ x a ≤ 1 / 2) : Rounds (pulls x hx) 1 () 1 where
  on h _ := h ≤ 1
  start := le_rfl
  step _ _ h := by omega
  reset _ := rfl
  cap h _ := if h = 0 then 0 else 1
  cap_nonneg h _ := by split_ifs <;> norm_num
  cap_step {h s} a y hs := by
    have : h = 0 := by omega
    subst this
    have := (pulls x hx).pay_le s a y
    simpa [pulls] using this
  cap_le {h s} _ := by split_ifs <;> norm_num

/-- The noise of the examples: variance `1 / 100`. -/
noncomputable def hum : ℝ := 1 / 100

lemma hum_pos : 0 < hum := by unfold hum; norm_num

/-- The mean pull at an arm whose mean outcome is `1` is at least `9 / 20`, at an arm whose mean outcome is `0` at most `1 / 20`. -/
lemma pull_mean (b : Unit → ℝ) : Integrable (fun y : Unit → ℝ => clip01 (y ()) / 2 * cloud hum b y) ∧
    (b () = 1 → 9 / 20 ≤ ∫ y : Unit → ℝ, clip01 (y ()) / 2 * cloud hum b y) ∧ (b () = 0 → ∫ y : Unit → ℝ, clip01 (y ()) / 2 * cloud hum b y ≤ 1 / 20) := by
  obtain ⟨h0, h1, h2⟩ := cloud_moments hum_pos b ()
  have c0 : ∀ y, 0 ≤ cloud hum b y := fun y => Finset.prod_nonneg fun _ _ => by unfold Belief.normal; positivity
  have mc : Measurable fun y : Unit → ℝ => clip01 (y ()) / 2 := (clip01_meas.comp (measurable_pi_apply ())).div_const 2
  have i : Integrable (fun y : Unit → ℝ => clip01 (y ()) / 2 * cloud hum b y) :=
    h0.1.bdd_mul mc.aestronglyMeasurable (c := 1) (Filter.Eventually.of_forall fun y => by
      have := clip01_mem (y ()); rw [Real.norm_eq_abs, abs_of_nonneg (by linarith)]; linarith)
  have i2 : Integrable (fun y : Unit → ℝ => 5 / 2 * ((y () - b ()) ^ 2 * cloud hum b y) + 1 / 40 * cloud hum b y) := (h2.1.const_mul _).add (h0.1.const_mul _)
  have v2 : ∫ y : Unit → ℝ, (5 / 2 * ((y () - b ()) ^ 2 * cloud hum b y) + 1 / 40 * cloud hum b y) = 1 / 20 := by
    rw [integral_add (h2.1.const_mul _) (h0.1.const_mul _), integral_const_mul, integral_const_mul, h2.2, h0.2]; unfold hum; norm_num
  have sq : ∀ t : ℝ, |t| ≤ 5 * t ^ 2 + 1 / 20 := fun t => by nlinarith [sq_nonneg (|t| - 1 / 10), sq_abs t]
  refine ⟨i, fun hb => ?_, fun hb => ?_⟩
  · have h3 : ∫ y : Unit → ℝ, (1 / 2 * cloud hum b y - (5 / 2 * ((y () - b ()) ^ 2 * cloud hum b y) + 1 / 40 * cloud hum b y)) = 9 / 20 := by
      rw [integral_sub (h0.1.const_mul _) i2, v2, integral_const_mul, h0.2]; norm_num
    rw [← h3]
    refine integral_mono ((h0.1.const_mul _).sub i2) i fun y => ?_
    have s := sq (y () - b ())
    have k : 1 - |y () - b ()| ≤ clip01 (y ()) := by
      rw [hb]; unfold clip01
      refine le_max_of_le_right (le_min ?_ (by linarith [abs_nonneg (y () - 1)]))
      linarith [neg_abs_le (y () - 1)]
    have := mul_le_mul_of_nonneg_right (show 1 / 2 - (5 / 2 * (y () - b ()) ^ 2 + 1 / 40) ≤ clip01 (y ()) / 2 by linarith) (c0 y)
    dsimp only; linarith
  · rw [← v2]
    refine integral_mono i i2 fun y => ?_
    have s := sq (y () - b ())
    have k : clip01 (y ()) ≤ |y () - b ()| := by
      rw [hb, sub_zero]; unfold clip01
      exact max_le (abs_nonneg _) ((min_le_left _ _).trans (le_abs_self _))
    have := mul_le_mul_of_nonneg_right (show clip01 (y ()) / 2 ≤ 5 / 2 * (y () - b ()) ^ 2 + 1 / 40 by linarith) (c0 y)
    dsimp only; linarith

variable {Z : Type*} [MeasurableSpace Z] {M : Memo Unit A (Unit → ℝ) Z} {x : A → ℝ} {hx : ∀ a, 0 ≤ x a ∧ x a ≤ 1 / 2}

/-- The mean pay of arm `a`. -/
noncomputable def earns (μ : A → ℝ) (x : A → ℝ) (a : A) : ℝ :=
  (∫ y : Unit → ℝ, clip01 (y ()) / 2 * cloud hum (fun _ => μ a) y) + x a

variable {μ : A → ℝ}

lemma arm_meas (μ : A → ℝ) : Measurable fun p : Unit × A => (fun _ : Unit => μ p.2) := Measurable.of_eval fun _ => (measurable_of_finite μ).comp measurable_snd

/-- The true world of the examples: arm `a` has mean outcome `μ a`. -/
noncomputable def arms (μ : A → ℝ) : Kernel (Unit × A) (Unit → ℝ) := truth hum hum_pos (fun _ a _ => μ a) (arm_meas μ)

noncomputable instance (μ : A → ℝ) : IsMarkovKernel (arms μ) := by unfold arms; infer_instance

lemma earns_eq (s : Unit) (a : A) : ∫ y, (pulls x hx).pay s a y ∂(arms μ (s, a)) = earns μ x a := by
  have h := pull_mean fun _ => μ a
  have h0 := (cloud_moments hum_pos (fun _ : Unit => μ a) ()).1
  rw [arms, truth_integral]
  have e : ∀ y : Unit → ℝ, (pulls x hx).pay s a y * cloud hum (fun _ => μ a) y = clip01 (y ()) / 2 * cloud hum (fun _ => μ a) y + x a * cloud hum (fun _ => μ a) y :=
    fun y => by simp only [pulls]; ring
  simp only [e]
  rw [integral_add h.1 (h0.1.const_mul _), integral_const_mul, h0.2, mul_one]; rfl

lemma earns_worth (g : ℕ → Unit → A) : worth (pulls x hx) (arms μ) g 1 () = earns μ x (g 0 ()) := by
  rw [worth]; simp only [worth, add_zero]; exact earns_eq _ _

/-- An agent whose every pull, while `inv` holds, earns at most `p`, earns at most `n p` in `n` pulls. -/
lemma earns_ret {tr : Z → Z} (htr : Measurable tr) (c : Claims (pulls x hx) M (one_pull x hx)) {inv : ℕ → Full Unit Z → Prop} {p : ℝ} (p0 : 0 ≤ p)
    (hk : ∀ n z y, inv (n + 1) z → inv n (next (pulls x hx) M tr 1 z (c.play z) y)) (h : ∀ n z, inv (n + 1) z → earns μ x (c.play z) ≤ p) (n : ℕ)
    (z : Full Unit Z) (hz : inv n z) : (real (pulls x hx) (arms μ)).ret z.1 (agent c htr z) Prod.fst 1 n ≤ n * p := by
  have w : ∀ n z, inv n z → walk tr c (arms μ) (wage c (arms μ)) n z ≤ ENNReal.ofReal (n * p) := by
    intro n
    induction n with
    | zero => intro z _; simp [walk]
    | succ n ih =>
      intro z hz
      rw [walk, wage_eq, earns_eq]
      refine (add_le_add (ENNReal.ofReal_le_ofReal (h _ z hz)) (lintegral_mono fun y => ih _ (hk n z y hz))).trans (le_of_eq ?_)
      rw [lintegral_const, measure_univ, mul_one, ← ENNReal.ofReal_add p0 (by positivity)]
      congr 1; push_cast; ring
  have r := ret_eq (T := arms μ) htr c z n
  have := (r.2 ▸ w n z hz : ENNReal.ofReal _ ≤ _)
  exact (ENNReal.ofReal_le_ofReal_iff (by positivity)).1 this

section Aim

variable {Θ Λ k : Type*} [MeasurableSpace Θ] [MeasurableSpace Λ] [Fintype k] [DecidableEq k] [Nonempty k]
  {G : Setup (Θ × Unit) A k Unit} {κ : ℝ} {hκ : 0 ≤ κ} {Q : Notes Unit A (Unit → ℝ) Λ}

/-- With one pull to go, the target is the pay the memory predicts plus the bonus. -/
lemma aim (hv : G.v = hum) (c : Claims (pulls x hx) (learnMemo G κ hκ Q) (one_pull x hx)) (z : LBel k Unit Θ Λ) (a : A) :
    target (pulls x hx) (learnMemo G κ hκ Q) c.V z 0 () a =
      (∫ y : Unit → ℝ, clip01 (y ()) / 2 * cloud hum (fun j => G.φ (z.2.1, ()) a ⬝ᵥ mean z j) y) + x a + κ / (2 * hum) * width G z (z.2.1, ()) a := by
  unfold target
  rw [show (learnMemo G κ hκ Q).bonus z () a = κ / (2 * hum) * width G z (z.2.1, ()) a by rw [← hv]; rfl]
  congr 1
  simp only [c.V_zero, add_zero]
  have w := world_integral G (mean z) (z.2.1, ()) a fun y => (pulls x hx).pay () a y
  refine Eq.trans w ?_
  rw [lik_cloud, hv]
  set b : Unit → ℝ := fun j => G.φ (z.2.1, ()) a ⬝ᵥ mean z j
  have h := pull_mean b
  have h0 := (cloud_moments hum_pos b ()).1
  have e : ∀ y : Unit → ℝ, (pulls x hx).pay () a y * cloud hum b y = clip01 (y ()) / 2 * cloud hum b y + x a * cloud hum b y := fun y => by simp only [pulls]; ring
  simp only [e]
  rw [integral_add h.1 (h0.1.const_mul _), integral_const_mul, h0.2, mul_one]

end Aim

end Bandit

/-! #### Neither path can be dropped -/

/-- Two arms that look the same to the network: one feature, always `1`. -/
noncomputable def twins : Setup (Unit × Unit) Bool Unit Unit where
  φ _ _ _ := 1
  φ_meas := measurable_const
  v := hum
  v_pos := hum_pos
  move s _ _ := s
  move_meas := measurable_fst.fst

/-- The good arm has mean outcome `1`, the other `0`. -/
def good (a : Bool) : ℝ := if a then 1 else 0

/-- The bad arm carries a known extra of `1 / 20`. -/
noncomputable def lure (a : Bool) : ℝ := if a then 0 else 1 / 20

lemma lure_mem (a : Bool) : 0 ≤ lure a ∧ lure a ≤ 1 / 2 := by unfold lure; split_ifs <;> norm_num

/-- **Neither path can be dropped.** Two arms with the same features. One readout has no misfit anywhere on the agent's own path, another none on the
path of the best plan. Yet for every bonus, every start of the memory, every trainer and every critic without error that is greedy for its own
target, the loss over `N` episodes is at least `7 / 20 N`, where an episode pays at most one. -/
theorem twins_loss {Λ : Type*} [MeasurableSpace Λ] {κ : ℝ} (hκ : 0 ≤ κ) (Q : Notes Unit Bool (Unit → ℝ) Λ)
    (c : Critic (pulls lure lure_mem) (learnMemo twins κ hκ Q) (one_pull lure lure_mem)) (hc : Sharp c)
    {tr : LBel Unit Unit Unit Λ → LBel Unit Unit Unit Λ} (htr : Measurable tr) (z0 : LBel Unit Unit Unit Λ) (N : ℕ) :
    own (μ := fun _ a _ => good a) tr c.toClaims (arm_meas good) (fun _ _ _ => 0) (N * 1) ((), z0, z0, 1) = 0 ∧
    plan (μ := fun _ a _ => good a) tr c.toClaims (arm_meas good) (fun _ _ _ => 1) (fun _ _ => true) (N * 1) ((), z0, z0, 1) = 0 ∧
    7 / 20 * N ≤ N * worth (pulls lure lure_mem) (arms good) (fun _ _ => true) 1 () -
      (real (pulls lure lure_mem) (arms good)).ret () (agent c.toClaims htr ((), z0, z0, 1)) Prod.fst 1 (N * 1) := by
  let inv : ℕ → Full Unit (LBel Unit Unit Unit Λ) → Prop := fun _ x => x.2.2.2 = 1
  have hk : ∀ n x a y, inv (n + 1) x → inv n (next (pulls lure lure_mem) (learnMemo twins κ hκ Q) tr 1 x a y) := fun n x a y h => by
    change (next _ _ _ _ _ _ _).2.2.2 = 1
    rw [next_clock', ite_eq_left (show x.2.2.2 ≤ 1 from (show x.2.2.2 = 1 from h).le)]
  have play : ∀ n x, inv n x → c.play x = false := fun n x h => by
    have h : x.2.2.2 = 1 := h
    by_contra hf
    have ht : c.act x.2.2.1 0 () = true := by
      have : c.play x = true := by simpa using hf
      unfold Claims.play at this; rwa [h] at this
    have g := hc.2 x.2.2.1 0 () false
    rw [ht, aim rfl, aim rfl] at g
    have e : width twins x.2.2.1 (x.2.2.1.2.1, ()) false = width twins x.2.2.1 (x.2.2.1.2.1, ()) true := rfl
    have e2 : twins.φ (x.2.2.1.2.1, ()) false = twins.φ (x.2.2.1.2.1, ()) true := rfl
    rw [e, e2] at g
    simp only [lure] at g
    norm_num at g
  refine ⟨?_, ?_, ?_⟩
  · refine (walk_congr_on (inv := inv 0) c.toClaims _ (fun x a y h => hk 0 x a y h) (fun x h => ?_) (N * 1) _ rfl).trans (walk_zero c.toClaims _ _ _)
    rw [play 0 x h]; simp [misfit, good]
  · have e : (dawn 1 fun z : LBel Unit Unit Unit Λ => trail (pulls lure lure_mem) (truth twins.v twins.v_pos (fun _ a _ => good a) (arm_meas good)) (fun _ _ => true)
        (misfit twins (fun _ a _ => good a) (fun _ _ _ => 1) z.2.1) 1 ()) = fun _ : Full Unit (LBel Unit Unit Unit Λ) => 0 := by
      funext x; unfold dawn; split_ifs
      · simp [trail, misfit, good, twins, dotProduct]
      · rfl
    unfold plan
    rw [e]; exact walk_zero c.toClaims _ _ _
  · have m1 := (pull_mean fun _ => good true).2.1 rfl
    have m0 := (pull_mean fun _ => good false).2.2 rfl
    have r := earns_ret (μ := good) htr c.toClaims (inv := inv) (p := 1 / 10) (by norm_num) (fun n z y h => hk n z _ y h) (fun n z h => by
      rw [play (n + 1) z h]; unfold earns; simp only [lure]; norm_num; linarith) (N * 1) ((), z0, z0, 1) rfl
    rw [earns_worth]
    have w : 9 / 20 ≤ earns good lure true := by unfold earns; simp only [lure]; norm_num; linarith
    have := mul_le_mul_of_nonneg_left w (Nat.cast_nonneg (α := ℝ) N)
    push_cast at r
    linarith

/-! #### New features can wipe the memory out, however well they fit -/

section Churn

variable {N : ℕ}

/-- Arm `0` has mean outcome `1`, all others `0`. -/
def first (a : Fin (N + 1)) : ℝ := if a = 0 then 1 else 0

/-- No extras. -/
lemma none_mem (_ : Fin (N + 1)) : 0 ≤ (0 : ℝ) ∧ (0 : ℝ) ≤ 1 / 2 := by norm_num

/-- Network `ϑ` sees two features: the mean outcome of the arm, exactly, and a mark, `2`, on arm `ϑ + 1` alone. -/
noncomputable def fads (N : ℕ) : Setup (ℕ × Unit) (Fin (N + 1)) (Fin 2) Unit where
  φ x a := ![first a, if (a : ℕ) = x.1 + 1 then 2 else 0]
  φ_meas := measurable_from_prod_countable_left fun a => by
    have h : Measurable fun n : ℕ => (![first a, if (a : ℕ) = n + 1 then 2 else 0] : Fin 2 → ℝ) := measurable_of_countable _
    exact h.comp measurable_fst
  v := hum
  v_pos := hum_pos
  move s _ _ := s
  move_meas := measurable_fst.fst

/-- `P = 1`, `S = 0`, for every network. -/
noncomputable def bare (_ : ℕ) : Core (Fin 2) Unit := (⟨1, PosDef.one⟩, 0)

lemma write_zero {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] {v : ℝ} (hv : 0 < v) (y : m → ℝ) (b : Core k m) :
    write hv 0 y b = b := by
  have h1 : Belief.stepP v 0 b.1.1 = b.1.1 := by simp [Belief.stepP, Belief.kda, Belief.gain]
  have h2 : Belief.stepS v 0 y b.1.1 b.2 = b.2 := by simp [Belief.stepS, Belief.kda, Belief.gain]
  exact Prod.ext (Subtype.ext h1) h2

lemma replay_dull {S A Θ k m : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Θ] [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m]
    {G : Setup (Θ × S) A k m} {prior : Θ → Core k m} (ϑ : Θ) (f : ℕ → (S × A) × (m → ℝ)) :
    ∀ n, (∀ i < n, G.φ (ϑ, (f i).1.1) (f i).1.2 = 0) → replay G prior ϑ n f = prior ϑ
  | 0, _ => rfl
  | n + 1, h => by rw [replay, h n (Nat.lt_succ_self n), write_zero, replay_dull ϑ f n fun i hi => h i (hi.trans (Nat.lt_succ_self n))]

/-- What holds at every start: the network counts the episodes, episode `i` pulled arm `i + 1`, and the memory is back to its prior. -/
def faddish (n : ℕ) (z : LBel (Fin 2) Unit ℕ (Tape Unit (Fin (N + 1)) Unit)) : Prop :=
  z.2.2.1 = z.2.1 ∧ z.2.1 + n ≤ N ∧ (∀ i < z.2.2.1, ((z.2.2.2 i).1.2 : ℕ) = i + 1) ∧ z.1 = bare z.2.1

lemma fads_zero {ϑ i : ℕ} (a : Fin (N + 1)) (h : (a : ℕ) = i + 1) (hi : i ≠ ϑ) : (fads N).φ (ϑ, ()) a = 0 := by
  have h0 : a ≠ 0 := fun h0 => by rw [h0] at h; simp at h
  funext j; fin_cases j
  · simp [fads, first, h0]
  · simp [fads, h, hi]

/-- **New features can wipe the memory out.** A bandit with `N + 1` arms, played for `N` episodes. The next network is fixed in advance, its features
predict every mean outcome exactly with the one readout `(1, 0)` all networks share, and the memory is rebuilt by exact replay. So there is no misfit
anywhere, the first distance to the readout is `1`, and no swap makes it larger. Yet for every bonus `κ > 0` and every critic without error that is
greedy for its own target, the loss is at least `2 / 5 N`, where an episode pays at most one. -/
theorem fads_loss {κ : ℝ} (hκ : 0 < κ)
    (c : Critic (pulls (fun _ : Fin (N + 1) => 0) none_mem) (learnMemo (fads N) κ hκ.le taping) (one_pull _ none_mem)) (hc : Sharp c)
    (f0 : ℕ → (Unit × Fin (N + 1)) × (Unit → ℝ)) :
    (∀ ϑ s a, misfit (fads N) (fun _ a _ => first a) (fun _ _ => ![1, 0]) ϑ s a = 0) ∧
    gap (fun _ _ => ![1, 0]) (opening bare 0 f0) = 1 ∧
    jolt (μ := fun _ a _ => first a) (rehearse (fads N) bare fun z => z.2.1 + 1) c.toClaims (arm_meas first) (fun _ _ => ![1, 0]) (N * 1)
      ((), opening bare 0 f0, opening bare 0 f0, 1) = 0 ∧
    2 / 5 * N ≤ N * worth (pulls (fun _ : Fin (N + 1) => 0) none_mem) (arms first) (fun _ _ => 0) 1 () -
      (real (pulls (fun _ : Fin (N + 1) => 0) none_mem) (arms first)).ret () (agent (tr := rehearse (fads N) bare fun z => z.2.1 + 1) c.toClaims
        (rehearse_meas ((measurable_of_countable fun n : ℕ => n + 1).comp measurable_snd.fst))
        ((), opening bare 0 f0, opening bare 0 f0, 1)) Prod.fst 1 (N * 1) := by
  set T := arms (first (N := N))
  set tr := rehearse (fads N) bare fun z : LBel (Fin 2) Unit ℕ (Tape Unit (Fin (N + 1)) Unit) => z.2.1 + 1
  let inv : ℕ → Full Unit (LBel (Fin 2) Unit ℕ (Tape Unit (Fin (N + 1)) Unit)) → Prop := fun n x => x.2.2.2 = 1 ∧ x.2.2.1 = x.2.1 ∧ faddish n x.2.1
  have gb : ∀ z : LBel (Fin 2) Unit ℕ (Tape Unit (Fin (N + 1)) Unit), z.1 = bare z.2.1 → gap (fun _ _ => ![1, 0]) z = 1 := fun z h => by
    rw [gap_eq, h]; simp [bare, Belief.energy, dotProduct, Fin.sum_univ_two]
  -- the arm the new network marks is the one that gets pulled
  have play : ∀ n x, inv (n + 1) x → ((c.play x : Fin (N + 1)) : ℕ) = x.2.1.2.1 + 1 := fun n x h => by
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
    by_contra hf
    have hb : x.2.1.2.1 + 1 < N + 1 := by omega
    have g := hc.2 x.2.2.1 0 () ⟨x.2.1.2.1 + 1, hb⟩
    have e : c.act x.2.2.1 0 () = c.play x := by unfold Claims.play; rw [h1]
    rw [e, aim rfl, aim rfl, h2] at g
    have mz : ∀ (a : Fin (N + 1)) (j : Unit), (fads N).φ (x.2.1.2.1, ()) a ⬝ᵥ mean x.2.1 j = 0 := fun a j => by
      unfold mean; rw [h6]; simp [bare, dotProduct]
    simp only [mz] at g
    have wd : ∀ a : Fin (N + 1), width (fads N) x.2.1 (x.2.1.2.1, ()) a = first a ^ 2 + (if (a : ℕ) = x.2.1.2.1 + 1 then 2 else 0) ^ 2 := fun a => by
      unfold width; rw [h6]; simp [bare, fads, dotProduct, Fin.sum_univ_two, sq]
    rw [wd, wd, ite_eq_left rfl, ite_eq_right hf] at g
    have f1 : first (c.play x) ^ 2 ≤ 1 := by unfold first; split_ifs <;> norm_num
    have k0 : 0 < κ / (2 * hum) := by have := hum_pos; positivity
    have g2 := sq_nonneg (first (N := N) ⟨x.2.1.2.1 + 1, hb⟩)
    have g3 : κ / (2 * hum) * (first (N := N) ⟨x.2.1.2.1 + 1, hb⟩ ^ 2 + 2 ^ 2) ≤ κ / (2 * hum) * (first (c.play x) ^ 2 + 0 ^ 2) := by linarith
    have g4 := le_of_mul_le_mul_left g3 k0
    norm_num at g4; linarith
  have swap : ∀ n x y, inv (n + 1) x → faddish n (tr ((learnMemo (fads N) κ hκ.le taping).upd x.2.1 x.1 (c.play x) y)) := fun n x y h => by
    have p := play n x h
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
    have tape : ∀ i < x.2.1.2.2.1 + 1, ((Function.update x.2.1.2.2.2 x.2.1.2.2.1 ((x.1, c.play x), y) i).1.2 : ℕ) = i + 1 := fun i hi => by
      rcases Nat.lt_succ_iff_lt_or_eq.1 hi with h | rfl
      · rw [Function.update_of_ne h.ne]; exact h5 i h
      · rw [Function.update_self]; dsimp only; rw [p, h3]
    refine ⟨?_, ?_, tape, ?_⟩
    · change x.2.1.2.2.1 + 1 = x.2.1.2.1 + 1; rw [h3]
    · change x.2.1.2.1 + 1 + n ≤ N; omega
    · refine replay_dull (x.2.1.2.1 + 1) _ _ fun i hi => ?_
      have hi : i < x.2.1.2.2.1 + 1 := hi
      exact fads_zero _ (tape i hi) (by omega)
  have hk : ∀ n x y, inv (n + 1) x → inv n (next (pulls (fun _ : Fin (N + 1) => 0) none_mem) (learnMemo (fads N) κ hκ.le taping) tr 1 x (c.play x) y) := fun n x y h => by
    have s := swap n x y h
    have h1 : x.2.2.2 ≤ 1 := h.1.le
    unfold next; dsimp only
    rw [ite_eq_left h1]
    exact ⟨rfl, rfl, s⟩
  have start : inv (N * 1) ((), opening bare 0 f0, opening bare 0 f0, 1) := ⟨rfl, rfl, rfl, by dsimp only; omega, fun i hi => absurd hi (Nat.not_lt_zero i), rfl⟩
  refine ⟨fun ϑ s a => ?_, gb _ rfl, ?_, ?_⟩
  · simp [misfit, fads, dotProduct, Fin.sum_univ_two]
  · -- a write cannot bring the memory closer than `1`, and a swap puts it back at `1`
    refine nonpos_iff_eq_zero.1 ((walk_mono_on (inv := inv) c.toClaims T (f := dusk c.toClaims T fun z =>
      ENNReal.ofReal (gap (fun _ _ => ![1, 0]) (tr z) - gap (fun _ _ => ![1, 0]) z)) (g := fun _ => 0)
      hk (fun n x h => ?_) (N * 1) _ start).trans (walk_zero c.toClaims T _ _).le)
    unfold dusk
    rw [ite_eq_left h.1.le]
    refine (lintegral_mono fun y => ?_).trans (lintegral_zero).le
    refine (ENNReal.ofReal_eq_zero.2 (sub_nonpos.2 ?_)).le
    rw [gb _ (swap n x y h).2.2.2]
    have p := play n x h
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
    rw [gap_eq]
    simp only [Finset.univ_unique, Finset.sum_singleton]
    refine le_trans ?_ (energy_step hum_pos x.2.1.1.1.2 x.2.1.1.2 _ _ y).ge
    have h0 : c.play x ≠ 0 := fun h0 => by rw [h0] at p; simp at p
    have e1 : (fads N).φ (x.2.1.2.1, x.1) (c.play x) = ![0, 2] := by
      change ![first (c.play x), if ((c.play x : Fin (N + 1)) : ℕ) = x.2.1.2.1 + 1 then 2 else 0] = _
      rw [ite_eq_left p]; simp [first, h0]
    rw [e1, h6]
    simp only [bare, Belief.energy, Belief.spread]
    have hv := hum_pos
    simp [dotProduct, Fin.sum_univ_two]
    have : y () ^ 2 / (hum + 2 * 2) ≤ y () ^ 2 / hum := div_le_div_of_nonneg_left (sq_nonneg _) hv (by linarith)
    linarith
  · have m1 := (pull_mean fun _ => first (0 : Fin (N + 1))).2.1 rfl
    have r := earns_ret (μ := first) (rehearse_meas ((measurable_of_countable fun n : ℕ => n + 1).comp measurable_snd.fst)) c.toClaims (inv := inv) (p := 1 / 20)
      (by norm_num) (fun n z y h => hk n z y h) (fun n z h => by
        have p := play n z h
        have h0 : c.play z ≠ 0 := fun h0 => by rw [h0] at p; simp at p
        have := (pull_mean fun _ => first (c.play z)).2.2 (by simp [first, h0])
        unfold earns; linarith) (N * 1) _ start
    rw [earns_worth]
    have w : 9 / 20 ≤ earns (first (N := N)) (fun _ => 0) 0 := by unfold earns; linarith
    have := mul_le_mul_of_nonneg_left w (Nat.cast_nonneg (α := ℝ) N)
    push_cast at r
    linarith

end Churn

#print axioms learned_loss
#print axioms learned_loss_real
#print axioms taught_le
#print axioms errs_le
#print axioms learned_rate
#print axioms misfit_rate
#print axioms carry_rate
#print axioms replay_errs
#print axioms replay_rate
#print axioms size_rel
#print axioms swell_replay
#print axioms exists_sharp
#print axioms best_plan
#print axioms twins_loss
#print axioms fads_loss

end Bamdp.Learned
