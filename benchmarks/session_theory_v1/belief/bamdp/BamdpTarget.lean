import BamdpBalance
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Kernel.Basic

/-!
# Within a polynomial factor of the Bayes optimum, episodes included

An episode is a list of visits. A target is a place where something can be learned: in an episodic problem a step, state and action. The first state is
one more target. The rule reads only the belief about the world, once per episode:

* for each target `j` find the plan `s j` with the least expected value of (loss of the plan in the world) / (chance, in that world, that it visits `j`),
* draw a target with chance proportional to 1 / (predicted loss of its plan), and follow that plan for the whole episode.

(If some plan has predicted loss 0 the rule takes one. The quotient counts as 0 in worlds where the plan loses nothing, and as infinite where it loses and never visits `j`.)
A target whose least quotient is infinite is left out of the draw, unless all are (`Draw.Tidy`). Every plan reaches it too rarely, or never, in worlds where the plan loses. The
competitor cannot be about to visit it with everything before it settled, so the proof needs no share for it. In ordinary problems there are such targets, and any plan is a best one for them, the worst included.

`target_ratio`: it loses at most `ρ r` times what any other agent loses, for every prior and number of episodes. `ρ` is the number of targets for the
rule above, `r` the most targets one plan can visit.
`markov_ratio`: unknown first state, transitions and pay, `T` steps, plans that act by step and state: `(1 + T S A) (1 + T S)`.
`mdp_ratio`: plans that also react to what they saw earlier in the episode: `(1 + T S A)²`. With `T = 1` both cover states that arrive by a fixed unknown
law, with the same unknown world behind the pay in all states.
`tries_ratio`: one visit per episode: the number of sources of outcomes, however many behaviours use them.
`lookahead_ratio`, `mdp_lookahead_ratio`: the same factor without draws, for least loss now plus loss of the rule in the episodes left. This agent must know how many are left.

Proof. Rule and competitor read one tape with a list of outcomes per target. While the rule has played fewer episodes than the competitor will, the
competitor makes a visit that the rule has not covered. Go through the competitor's episodes in order and take the first such visit, to `b` under plan `σ`. Everything the
competitor saw before it is already known to the rule, so target and plan are settled by what the rule has seen. The visit cost the competitor at least
the least expected loss per chance of a visit to `b`, which is what the rule pays, and the rule spends as much on `b` as on any other target.

What it does not say.
* The agents compared choose a plan at the start of an episode. A plan may react within the episode through a finite memory. The rule updates its belief between episodes.
* Finding the plan `s j` is a search over all plans. The least expected ratio averages over worlds, so it is not one dynamic programme. No claim that it can be computed fast.
* A target is visited at most once per episode, hence the step inside the target and the factor `T`. If the same state and action pay the same at every step, that is
  a prior in which these targets are copies, and the bound does not use it.
* Countably many outcomes, finitely many states, actions, steps and memory values `M`. The memory sees every outcome of the episode, the first included. With infinitely many outcomes it
  cannot hold them all, so the class of competitors only approaches the Bayes optimum as `M` grows. The factor does not depend on `M`, but the rule does: its plans are from the same class. The loss is against knowing the world. No discount between episodes.
* Pay is bounded in `markov_ratio`, `mdp_ratio` and `mdp_lookahead_ratio`, and loss per episode in `tries_ratio`.
* `N` is the same for both agents. Rules that never probe have no such bound, among them drawing each action by 1 / (its own
  predicted loss): see `BamdpLocal`.
* The other agent reads everything seen so far and draws fresh lots in each episode. Lots it keeps for later episodes are not in the statement. They add nothing, since the bound holds for
  each value of them.

Prior work. Sellke and Valiant (arXiv 2607.12389, 2026) prove that Thompson sampling makes at most twice the mistakes of any policy, for each horizon and each prior with independent arms, as Guha and Munagala
(COLT 2014) conjectured. That counts plays of an arm that is not the best, not pay lost, and needs independent arms. `BamdpLocal` shows that one drawn world per episode has no fixed factor when a probe is needed.
Foster, Kakade, Qian and Rakhlin (arXiv 2112.13487, Algorithm 4, PC-IGW) use nearly the same two steps in one estimated world: for each step, state and action the plan with the largest chance of a visit / (constant + η · pay given up),
then a draw with chance 1 / (λ + η · pay given up). With one world the first step is a linear programme. They bound the decision-estimation coefficient by `95 H³ S A / γ`, and with it regret in the worst world. That is no comparison with the
Bayes optimum. Here the quotient is averaged over the believed worlds, without constants to tune, and the bound is a factor. No claim that this is new.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Target

/-! ### Episodes as trees of visits -/

/-- One episode under a fixed plan: which target is visited next, given what was seen. -/
inductive Tree (J Y : Type*)
  | stop : Tree J Y
  | ask (j : J) (k : Y → Tree J Y) : Tree J Y

variable {Θ J Y Pl I : Type*}

namespace Tree
variable [DecidableEq J]

/-- Targets visited when target `j` would show `u j`. -/
noncomputable def visit : Tree J Y → (J → Y) → Finset J
  | stop, _ => ∅
  | ask j k, u => insert j (visit (k (u j)) u)

/-- The first visit to a target outside `C`. -/
noncomputable def out : Tree J Y → (J → Prop) → (J → Y) → Option J
  | stop, _, _ => none
  | ask j k, C, u => if C j then out (k (u j)) C u else some j

/-- What is seen: the outcomes of the visited targets. -/
noncomputable def seen (t : Tree J Y) (u : J → Y) : J → Option Y := fun j => if j ∈ t.visit u then some (u j) else none

variable {C C' : J → Prop} {u u' : J → Y} {j : J}

lemma seen_mem {t : Tree J Y} (h : j ∈ t.visit u) : t.seen u j = some (u j) := if_pos h
lemma seen_not {t : Tree J Y} (h : j ∉ t.visit u) : t.seen u j = none := if_neg h

lemma out_some {t : Tree J Y} : t.out C u = some j → j ∈ t.visit u ∧ ¬ C j := by
  induction t with
  | stop => simp [out]
  | ask i k ih =>
    rw [out]; split_ifs with h
    · exact fun h1 => ⟨Finset.mem_insert_of_mem (ih _ h1).1, (ih _ h1).2⟩
    · rintro ⟨⟩; exact ⟨Finset.mem_insert_self _ _, h⟩

lemma out_none {t : Tree J Y} : t.out C u = none → ∀ j ∈ t.visit u, C j := by
  induction t with
  | stop => simp [visit]
  | ask i k ih =>
    rw [out]; split_ifs with h
    · intro h1 j hj
      rcases Finset.mem_insert.1 hj with rfl | hj
      · exact h
      · exact ih _ h1 j hj
    · simp

lemma out_mono {t : Tree J Y} (hC : ∀ i, C i → C' i) (hj : ¬ C' j) : t.out C u = some j → t.out C' u = some j := by
  induction t with
  | stop => simp [out]
  | ask i k ih =>
    rw [out, out]; split_ifs with h h' h'
    · exact ih _
    · exact absurd (hC _ h) h'
    · rintro ⟨⟩; exact absurd h' hj
    · exact id

lemma out_congr {t : Tree J Y} (h : ∀ i, C i → u i = u' i) : t.out C u = t.out C u' := by
  induction t with
  | stop => rfl
  | ask i k ih => rw [out, out]; split_ifs with hi; · rw [h i hi]; exact ih _
                  · rfl

lemma visit_congr {t : Tree J Y} (h : ∀ i ∈ t.visit u, u i = u' i) : t.visit u = t.visit u' := by
  induction t with
  | stop => rfl
  | ask i k ih =>
    rw [visit, visit, ← h i (Finset.mem_insert_self _ _)]
    rw [ih _ fun j hj => h j (Finset.mem_insert_of_mem hj)]

lemma seen_congr {t : Tree J Y} (h : ∀ i ∈ t.visit u, u i = u' i) : t.seen u = t.seen u' := by
  funext i; rw [seen, seen, ← visit_congr h]; split_ifs with hi; · rw [h i hi]
  rfl

end Tree

/-! ### The world -/

variable [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I]

/-- `lik j θ`: law of the outcome of a visit to target `j` in world `θ`. `tree σ`: the visits of an episode under plan `σ`. `cost σ θ`: what an
episode under plan `σ` is expected to lose in world `θ`. Any function will do here. In `mdp` it is the pay of the best plan for `θ` minus that of `σ`. -/
structure World (Θ J Y Pl : Type*) [MeasurableSpace Θ] [MeasurableSpace Y] where
  lik : J → Kernel Θ Y
  markov : ∀ j, IsMarkovKernel (lik j)
  tree : Pl → Tree J Y
  cost : Pl → Θ → ℝ≥0∞
  cost_meas : ∀ σ, Measurable (cost σ)

attribute [instance] World.markov

abbrev Hist (J Y : Type*) := List (J → Option Y)

namespace World
variable (G : World Θ J Y Pl)

/-- Outcomes of one episode, one per target. Only those of visited targets are seen. -/
noncomputable def draw (θ : Θ) : Measure (J → Y) := Measure.pi fun j => G.lik j θ
instance (θ : Θ) : IsProbabilityMeasure (G.draw θ) := by unfold draw; infer_instance

/-- Chance that an episode under `σ` visits `j`. -/
noncomputable def reach (σ : Pl) (j : J) (θ : Θ) : ℝ≥0∞ := G.draw θ {u | j ∈ (G.tree σ).visit u}

/-- Chance of the outcomes in the history, given the world. -/
noncomputable def like (H : Hist J Y) (θ : Θ) : ℝ≥0∞ := (H.map fun o => ∏ j, (o j).elim 1 fun y => G.lik j θ {y}).prod

/-- What is believed about the world after the history. -/
noncomputable def belief (μ : Measure Θ) (H : Hist J Y) : Measure Θ :=
  (μ.withDensity (G.like H) Set.univ)⁻¹ • μ.withDensity (G.like H)

/-- Expected sum of `q` over `n` more episodes in world `θ`, for an agent that takes plan `s H i` with chance `w H i` after history `H`. -/
noncomputable def total (q : Pl → Θ → (J → Y) → ℝ≥0∞) (w : Hist J Y → I → ℝ≥0∞) (s : Hist J Y → I → Pl) : ℕ → Hist J Y → Θ → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, H, θ => ∑ i, w H i * ∫⁻ u, (q (s H i) θ u + total q w s n (H ++ [(G.tree (s H i)).seen u]) θ) ∂G.draw θ

/-- Expected loss over `n` more episodes. -/
noncomputable def loss (w : Hist J Y → I → ℝ≥0∞) (s : Hist J Y → I → Pl) : ℕ → Hist J Y → Θ → ℝ≥0∞ := G.total (fun σ θ _ => G.cost σ θ) w s

end World

/-! ### Averages over countable outcomes -/

section Countable
variable {Ω : Type*} [MeasurableSpace Ω] [MeasurableSingletonClass Ω] [Countable Ω]

lemma meas_mass (G : World Θ J Y Pl) {T : Type*} [Fintype T] (e : T → J) (y : T → Y) : Measurable fun θ => (Measure.pi fun p => G.lik (e p) θ) {y} := by
  simp only [Measure.pi_singleton]
  exact Finset.measurable_prod _ fun p _ => (G.lik (e p)).measurable_coe (measurableSet_singleton _)

lemma meas_avg (G : World Θ J Y Pl) {T : Type*} [Fintype T] (e : T → J) {f : Θ → (T → Y) → ℝ≥0∞} (hf : ∀ y, Measurable fun θ => f θ y) :
    Measurable fun θ => ∫⁻ y, f θ y ∂Measure.pi fun p => G.lik (e p) θ := by
  simp only [lintegral_countable']
  simp only [ENNReal.tsum_eq_iSup_sum]
  exact Measurable.iSup fun s => Finset.measurable_sum _ fun y _ => (hf y).mul (meas_mass G e y)

end Countable

/-! ### Tapes and what is known of them -/

variable {N : ℕ}

/-- `y (j, k)` is what visit number `k` to target `j` would show. -/
abbrev Tape (J Y : Type*) (N : ℕ) := J × Fin N → Y

noncomputable def law (G : World Θ J Y Pl) (N : ℕ) (θ : Θ) : Measure (Tape J Y N) := Measure.pi fun p => G.lik p.1 θ
instance (G : World Θ J Y Pl) (θ : Θ) : IsProbabilityMeasure (law G N θ) := by unfold law; infer_instance

/-- The next outcome of every target after the counts `c`. -/
def fresh (c : J → ℕ) (y : Tape J Y N) (j : J) : Y := if h : c j < N then y (j, ⟨c j, h⟩) else default

/-- Counts after an episode. -/
noncomputable def adv (t : Tree J Y) (c : J → ℕ) (u : J → Y) (j : J) : ℕ := c j + if j ∈ t.visit u then 1 else 0

/-- Outcomes `z` within the counts `c`, outcomes `y` beyond. -/
def splice (c : J → ℕ) (z y : Tape J Y N) : Tape J Y N := fun p => if (p.2 : ℕ) < c p.1 then z p else y p

/-- `z` with `u` written at the counts `c`. -/
def put (c : J → ℕ) (z : Tape J Y N) (u : J → Y) : Tape J Y N := fun p => if (p.2 : ℕ) = c p.1 then u p.1 else z p

/-- The two tapes agree within the counts `c`. -/
def Agree (c : J → ℕ) (y y' : Tape J Y N) : Prop := ∀ p : J × Fin N, (p.2 : ℕ) < c p.1 → y p = y' p

lemma agree_splice (c : J → ℕ) (z y : Tape J Y N) : Agree c z (splice c z y) := fun p hp => by rw [splice, if_pos hp]
lemma agree_put (c : J → ℕ) (z : Tape J Y N) (u : J → Y) : Agree c z (put c z u) := fun p hp => by rw [put, if_neg hp.ne]
lemma Agree.mono {c c' : J → ℕ} (h : ∀ j, c j ≤ c' j) {y y' : Tape J Y N} (hy : Agree c' y y') : Agree c y y' := fun p hp => hy p (hp.trans_le (h _))
lemma le_adv (t : Tree J Y) (c : J → ℕ) (u : J → Y) (j : J) : c j ≤ adv t c u j := Nat.le_add_right _ _

lemma Agree.fresh {c m : J → ℕ} {y y' : Tape J Y N} (h : Agree c y y') {j : J} (hj : m j < c j) : fresh m y j = fresh m y' j := by
  unfold Target.fresh; split_ifs with h1
  · exact h _ hj
  · rfl

/-- Overwriting the entries at counts `c` of the targets in `V` with fresh outcomes does not change the law of the tape. -/
lemma law_rewrite (G : World Θ J Y Pl) (θ : Θ) {c : J → ℕ} (hc : ∀ j, c j < N) (V : Finset J) :
    ((G.draw θ).prod (law G N θ)).map (fun q p => if p.1 ∈ V ∧ (p.2 : ℕ) = c p.1 then q.1 p.1 else q.2 p) = law G N θ := by
  refine (Measure.pi_eq fun s _ => ?_).symm
  rw [Measure.map_apply Measurable.of_discrete (Set.to_countable _).measurableSet]
  have e : (fun (q : (J → Y) × Tape J Y N) (p : J × Fin N) => if p.1 ∈ V ∧ (p.2 : ℕ) = c p.1 then q.1 p.1 else q.2 p) ⁻¹' (Set.univ.pi s) =
      (Set.univ.pi fun j => if j ∈ V then s (j, ⟨c j, hc j⟩) else Set.univ) ×ˢ
        (Set.univ.pi fun p : J × Fin N => if p.1 ∈ V ∧ (p.2 : ℕ) = c p.1 then Set.univ else s p) := by
    ext q
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_imp_iff, Set.mem_prod]
    constructor
    · refine fun h => ⟨fun j => ?_, fun p => ?_⟩
      · split_ifs with hj
        · have := h (j, ⟨c j, hc j⟩); simpa [hj] using this
        · trivial
      · have := h p; split_ifs with hp
        · trivial
        · simpa [hp] using this
    · rintro ⟨h1, h2⟩ p
      split_ifs with hp
      · have := h1 p.1; rw [if_pos hp.1] at this
        convert this using 1; exact congrArg s (Prod.ext rfl (Fin.ext hp.2))
      · have := h2 p; rwa [if_neg hp] at this
  rw [e, Measure.prod_prod, World.draw, law, Measure.pi_pi, Measure.pi_pi, Fintype.prod_prod_type, Fintype.prod_prod_type, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  by_cases hj : j ∈ V
  · rw [if_pos hj, ← Finset.mul_prod_erase _ _ (Finset.mem_univ (⟨c j, hc j⟩ : Fin N)), ← Finset.mul_prod_erase _ (fun k => G.lik j θ (s (j, k))) (Finset.mem_univ (⟨c j, hc j⟩ : Fin N))]
    simp only [hj, true_and, if_true, measure_univ, one_mul]
    congr 1
    refine Finset.prod_congr rfl fun k hk => ?_
    rw [if_neg fun h => Finset.ne_of_mem_erase hk (Fin.ext h)]
  · simp [hj]

/-- Playing an episode with fresh outcomes and then filling the rest of the tape is the same as filling the tape at once. -/
lemma resample (G : World Θ J Y Pl) (θ : Θ) {c : J → ℕ} (hc : ∀ j, c j < N) (t : Tree J Y) (z : Tape J Y N) (f : Tape J Y N → ℝ≥0∞) :
    ∫⁻ u, ∫⁻ y, f (splice (adv t c u) (put c z u) y) ∂law G N θ ∂G.draw θ = ∫⁻ y, f (splice c z y) ∂law G N θ := by
  have part : ∀ {Ω : Type _} (v : Ω → Finset J) (F : Ω → ℝ≥0∞) (ω : Ω), F ω = ∑ V, if v ω = V then F ω else 0 := fun v F ω => by simp
  have e1 : ∫⁻ y, f (splice c z y) ∂law G N θ = ∑ V, ∫⁻ y, (if t.visit (fresh c y) = V then f (splice c z y) else 0) ∂law G N θ := by
    rw [← lintegral_finsetSum _ fun _ _ => Measurable.of_discrete]
    exact lintegral_congr fun y => part (fun y => t.visit (fresh c y)) (fun y => f (splice c z y)) y
  have e2 : ∫⁻ u, ∫⁻ y, f (splice (adv t c u) (put c z u) y) ∂law G N θ ∂G.draw θ =
      ∑ V, ∫⁻ u, ∫⁻ y, (if t.visit u = V then f (splice (adv t c u) (put c z u) y) else 0) ∂law G N θ ∂G.draw θ := by
    rw [← lintegral_finsetSum _ fun _ _ => Measurable.of_discrete]
    refine lintegral_congr fun u => ?_
    rw [← lintegral_finsetSum _ fun _ _ => Measurable.of_discrete]
    exact lintegral_congr fun y => part (fun _ => t.visit u) (fun y => f (splice (adv t c u) (put c z u) y)) y
  rw [e1, e2]
  refine Finset.sum_congr rfl fun V _ => ?_
  rw [← lintegral_prod (f := fun q : (J → Y) × Tape J Y N => if t.visit q.1 = V then f (splice (adv t c q.1) (put c z q.1) q.2) else 0) Measurable.of_discrete.aemeasurable]
  conv_rhs => rw [← law_rewrite G θ hc V, lintegral_map Measurable.of_discrete Measurable.of_discrete]
  refine lintegral_congr fun q => ?_
  set y' : Tape J Y N := fun p => if p.1 ∈ V ∧ (p.2 : ℕ) = c p.1 then q.1 p.1 else q.2 p with hy'
  have hf : ∀ j ∈ V, fresh c y' j = q.1 j := fun j hj => by rw [fresh, dif_pos (hc j)]; simp [hy', hj]
  by_cases hV : t.visit q.1 = V
  · have h2 : t.visit (fresh c y') = V := by rw [← hV]; exact (Tree.visit_congr fun i hi => (hf i (hV ▸ hi)).symm).symm
    rw [if_pos hV, if_pos h2]; congr 1; funext p
    simp only [splice, put, adv, hV, hy']
    rcases lt_trichotomy (p.2 : ℕ) (c p.1) with h | h | h
    · simp [h, h.ne, h.trans_le (Nat.le_add_right _ _)]
    · by_cases hp : p.1 ∈ V <;> simp [h, hp]
    · have h3 : ¬ (p.2 : ℕ) < c p.1 := h.not_gt
      have h4 : ¬ (p.2 : ℕ) < c p.1 + if p.1 ∈ V then 1 else 0 := by split_ifs <;> omega
      simp [h3, h4, h.ne']
  · rw [if_neg hV, if_neg]
    intro h2; apply hV; rw [← h2]
    exact (Tree.visit_congr fun i hi => hf i (h2 ▸ hi)).symm

/-! ### Histories -/

variable (G : World Θ J Y Pl) {μ : Measure Θ}

/-- Chance of what one episode shows. -/
noncomputable def odds (o : J → Option Y) (θ : Θ) : ℝ≥0∞ := ∏ j, (o j).elim 1 fun y => G.lik j θ {y}

variable {G}

lemma like_append (H : Hist J Y) (o : J → Option Y) (θ : Θ) : G.like (H ++ [o]) θ = G.like H θ * odds G o θ := by
  simp [World.like, odds]

lemma meas_odds (o : J → Option Y) : Measurable (odds G o) := by
  refine Finset.measurable_prod _ fun j _ => ?_
  cases o j with
  | none => exact measurable_const
  | some y => exact (G.lik j).measurable_coe (measurableSet_singleton _)

lemma meas_like (H : Hist J Y) : Measurable (G.like H) := by
  induction H using List.reverseRecOn with
  | nil => exact measurable_const (a := (1 : ℝ≥0∞))
  | append_singleton H o ih => rw [show G.like (H ++ [o]) = fun θ => G.like H θ * odds G o θ from funext fun θ => like_append H o θ]; exact ih.mul (meas_odds o)

lemma like_mul (H : Hist J Y) {f : Θ → ℝ≥0∞} (hf : Measurable f) : Measurable fun θ => G.like H θ * f θ := (meas_like H).mul hf

lemma visit_of_seen {t : Tree J Y} {u u' : J → Y} (h : t.seen u = t.seen u') : t.visit u = t.visit u' ∧ ∀ j ∈ t.visit u, u j = u' j := by
  have h1 : ∀ j, t.seen u j = t.seen u' j := fun j => congrFun h j
  have h2 : ∀ j, j ∈ t.visit u ↔ j ∈ t.visit u' := fun j => by
    have := h1 j
    by_cases hj : j ∈ t.visit u <;> by_cases hj' : j ∈ t.visit u' <;> simp_all [Tree.seen_mem, Tree.seen_not]
  refine ⟨Finset.ext h2, fun j hj => ?_⟩
  have := h1 j; rw [Tree.seen_mem hj, Tree.seen_mem ((h2 j).1 hj)] at this; exact Option.some.inj this

lemma seen_odds (t : Tree J Y) (u0 : J → Y) (θ : Θ) : G.draw θ {u | t.seen u = t.seen u0} = odds G (t.seen u0) θ := by
  have e : {u | t.seen u = t.seen u0} = Set.univ.pi fun j => if j ∈ t.visit u0 then {u0 j} else Set.univ := by
    ext u; simp only [Set.mem_setOf_eq, Set.mem_pi, Set.mem_univ, true_imp_iff]
    constructor
    · intro h j; split_ifs with hj
      · exact ((visit_of_seen h.symm).2 j hj).symm
      · trivial
    · intro h
      refine (Tree.seen_congr fun j hj => ?_).symm
      have := h j; rw [if_pos hj] at this; exact this.symm
  rw [e, World.draw, Measure.pi_pi, odds]
  refine Finset.prod_congr rfl fun j _ => ?_
  by_cases hj : j ∈ t.visit u0
  · rw [if_pos hj, Tree.seen_mem hj]; rfl
  · rw [if_neg hj, Tree.seen_not hj, measure_univ]; rfl

/-- Outcomes that show `o`. -/
noncomputable def rep {t : Tree J Y} (o : Set.range t.seen) : J → Y := (Set.mem_range.1 o.2).choose

lemma rep_seen {t : Tree J Y} (o : Set.range t.seen) : t.seen (rep o) = o := (Set.mem_range.1 o.2).choose_spec

/-- An average over an episode as a sum over what it shows. -/
lemma split (t : Tree J Y) {g : (J → Y) → ℝ≥0∞} (hg : ∀ u u', t.seen u = t.seen u' → g u = g u') (θ : Θ) :
    ∫⁻ u, g u ∂G.draw θ = ∑' o : Set.range t.seen, odds G o θ * g (rep o) := by
  have e : ∀ u, g u = ∑' o : Set.range t.seen, {u | t.seen u = o}.indicator (fun _ => g (rep o)) u := fun u => by
    rw [tsum_eq_single ⟨t.seen u, u, rfl⟩]
    · rw [Set.indicator_of_mem (by exact rfl)]
      exact hg _ _ (rep_seen ⟨t.seen u, u, rfl⟩).symm
    · intro o ho
      exact Set.indicator_of_notMem (fun h => ho (Subtype.ext (Eq.symm h))) _
  rw [lintegral_congr e, lintegral_tsum fun o => Measurable.of_discrete.aemeasurable]
  refine tsum_congr fun o => ?_
  rw [lintegral_indicator_const (Set.to_countable _).measurableSet, mul_comm]
  congr 1
  rw [← rep_seen o]; exact seen_odds t _ θ

/-- To compare averages over an episode, compare them after everything the episode can show. -/
lemma split_le (H : Hist J Y) (t : Tree J Y) {g g' : (J → Y) → Θ → ℝ≥0∞} (hg : ∀ u u', t.seen u = t.seen u' → g u = g u')
    (hg' : ∀ u u', t.seen u = t.seen u' → g' u = g' u') (mg : ∀ u, Measurable (g u)) (mg' : ∀ u, Measurable (g' u))
    (h : ∀ u, ∫⁻ θ, G.like (H ++ [t.seen u]) θ * g u θ ∂μ ≤ ∫⁻ θ, G.like (H ++ [t.seen u]) θ * g' u θ ∂μ) :
    ∫⁻ θ, G.like H θ * ∫⁻ u, g u θ ∂G.draw θ ∂μ ≤ ∫⁻ θ, G.like H θ * ∫⁻ u, g' u θ ∂G.draw θ ∂μ := by
  have e : ∀ {g : (J → Y) → Θ → ℝ≥0∞}, (∀ u u', t.seen u = t.seen u' → g u = g u') → (∀ u, Measurable (g u)) →
      ∫⁻ θ, G.like H θ * ∫⁻ u, g u θ ∂G.draw θ ∂μ = ∑' o : Set.range t.seen, ∫⁻ θ, G.like (H ++ [(o : J → Option Y)]) θ * g (rep o) θ ∂μ := by
    intro g hg mg
    refine Eq.trans (lintegral_congr fun θ => ?_) (lintegral_tsum (f := fun (o : Set.range t.seen) θ => G.like (H ++ [(o : J → Option Y)]) θ * g (rep o) θ)
      fun o => ((meas_like _).mul (mg _)).aemeasurable)
    rw [split t (fun u u' h => congrFun (hg u u' h) θ), ← ENNReal.tsum_mul_left]
    exact tsum_congr fun o => by rw [like_append, mul_assoc]
  rw [e hg mg, e hg' mg']
  refine ENNReal.tsum_le_tsum fun o => ?_
  have := h (rep o); rwa [rep_seen] at this

lemma meas_draw {f : (J → Y) → Θ → ℝ≥0∞} (hf : ∀ u, Measurable (f u)) : Measurable fun θ => ∫⁻ u, f u θ ∂G.draw θ :=
  meas_avg G (fun j : J => j) (f := fun θ u => f u θ) hf

lemma meas_law {f : Θ → Tape J Y N → ℝ≥0∞} (hf : ∀ y, Measurable fun θ => f θ y) : Measurable fun θ => ∫⁻ y, f θ y ∂law G N θ :=
  meas_avg G (fun p : J × Fin N => p.1) hf

lemma meas_reach (σ : Pl) (j : J) : Measurable (G.reach σ j) := by
  have h : ∀ θ, G.reach σ j θ = ∫⁻ u, (if j ∈ (G.tree σ).visit u then 1 else 0) ∂G.draw θ := fun θ => by
    rw [World.reach, ← lintegral_indicator_one (Set.to_countable _).measurableSet]; exact lintegral_congr fun u => by simp [Set.indicator]
  rw [funext h]; exact meas_draw fun u => measurable_const

lemma meas_total {q : Pl → Θ → (J → Y) → ℝ≥0∞} (hq : ∀ σ u, Measurable fun θ => q σ θ u) {w : Hist J Y → I → ℝ≥0∞} {s : Hist J Y → I → Pl} :
    ∀ n H, Measurable (G.total q w s n H)
  | 0, _ => measurable_const
  | n + 1, H => Finset.measurable_sum _ fun i _ => measurable_const.mul (meas_draw fun u => (hq _ _).add (meas_total hq n _))

lemma meas_loss {w : Hist J Y → I → ℝ≥0∞} {s : Hist J Y → I → Pl} (n H) : Measurable (G.loss w s n H) := meas_total (fun σ _ => G.cost_meas σ) n H

/-! ### The competitor on a tape -/

variable (G)

/-- What target `j` costs per visit when plan `σ` is used to get there. -/
noncomputable def price (σ : Pl) (j : J) (θ : Θ) : ℝ≥0∞ := G.cost σ θ / G.reach σ j θ

lemma meas_price (σ : Pl) (j : J) : Measurable (price G σ j) := (G.cost_meas σ).div (meas_reach σ j)

variable (h : Hist J Y → Pl)

/-- Its first visit that the counts `c` do not cover, with the plan it used. It has the counts `m` and the history `K`. -/
noncomputable def ahead : ℕ → (J → ℕ) → Hist J Y → Tape J Y N → (J → ℕ) → Option (Pl × J)
  | 0, _, _, _, _ => none
  | n + 1, m, K, y, c => ((G.tree (h K)).out (fun j => m j < c j) (fresh m y)).elim
      (ahead n (adv (G.tree (h K)) m (fresh m y)) (K ++ [(G.tree (h K)).seen (fresh m y)]) y c) fun b => some (h K, b)

/-- Targets of an episode that the counts `c` do not cover. -/
noncomputable def open' (t : Tree J Y) (m c : J → ℕ) (u : J → Y) : Finset J := (t.visit u).filter fun j => c j ≤ m j

/-- Prices of all its visits that `c` does not cover. -/
noncomputable def due : ℕ → (J → ℕ) → Hist J Y → Tape J Y N → (J → ℕ) → Θ → ℝ≥0∞
  | 0, _, _, _, _, _ => 0
  | n + 1, m, K, y, c, θ => ∑ j ∈ open' (G.tree (h K)) m c (fresh m y), price G (h K) j θ +
      due n (adv (G.tree (h K)) m (fresh m y)) (K ++ [(G.tree (h K)).seen (fresh m y)]) y c θ

/-- The same without the first one. -/
noncomputable def rest : ℕ → (J → ℕ) → Hist J Y → Tape J Y N → (J → ℕ) → Θ → ℝ≥0∞
  | 0, _, _, _, _, _ => 0
  | n + 1, m, K, y, c, θ => ((G.tree (h K)).out (fun j => m j < c j) (fresh m y)).elim
      (rest n (adv (G.tree (h K)) m (fresh m y)) (K ++ [(G.tree (h K)).seen (fresh m y)]) y c θ) fun b =>
      ∑ j ∈ (open' (G.tree (h K)) m c (fresh m y)).erase b, price G (h K) j θ +
        due G h n (adv (G.tree (h K)) m (fresh m y)) (K ++ [(G.tree (h K)).seen (fresh m y)]) y c θ

variable {G h} {c c' m : J → ℕ} {K : Hist J Y} {y y' : Tape J Y N} {σ : Pl} {b : J}

lemma meas_due : ∀ n m K, Measurable (due G h n m K y c)
  | 0, _, _ => measurable_const
  | n + 1, _, _ => (Finset.measurable_sum _ fun j _ => meas_price G _ j).add (meas_due n _ _)

lemma meas_rest : ∀ n m K, Measurable (rest G h n m K y c)
  | 0, _, _ => measurable_const
  | n + 1, m, K => by
    simp only [rest]
    cases (G.tree (h K)).out (fun j => m j < c j) (fresh m y) with
    | none => exact meas_rest n _ _
    | some b => exact (Finset.measurable_sum _ fun j _ => meas_price G _ j).add (meas_due n _ _)

lemma due_eq (θ : Θ) : ∀ n m K, ahead G h n m K y c = some (σ, b) → due G h n m K y c θ = price G σ b θ + rest G h n m K y c θ := by
  intro n
  induction n with
  | zero => intro m K h1; simp [ahead] at h1
  | succ n ih =>
    intro m K
    simp only [ahead, due, rest]
    cases ho : (G.tree (h K)).out (fun j => m j < c j) (fresh m y) with
    | none =>
      intro h1
      rw [open', Finset.filter_eq_empty_iff.2 fun j hj => not_le.2 (Tree.out_none ho j hj), Finset.sum_empty, zero_add]
      exact ih _ _ h1
    | some b' =>
      intro h1
      obtain ⟨rfl, rfl⟩ := Prod.ext_iff.1 (Option.some.inj h1)
      have hb := Tree.out_some ho
      have hm : b' ∈ open' (G.tree (h K)) m c (fresh m y) := Finset.mem_filter.2 ⟨hb.1, not_lt.1 hb.2⟩
      simp only [Option.elim]
      rw [← add_assoc, Finset.add_sum_erase _ (fun j => price G (h K) j θ) hm]

lemma due_mono (hc : ∀ j, c j ≤ c' j) (θ : Θ) : ∀ n m K, due G h n m K y c' θ ≤ due G h n m K y c θ
  | 0, _, _ => le_rfl
  | n + 1, _, _ => add_le_add (Finset.sum_le_sum_of_subset (Finset.monotone_filter_right _ fun j _ hj => (hc j).trans hj)) (due_mono hc θ n _ _)

/-- If the new counts leave the first open visit open, it stays the first. -/
lemma ahead_stay (hc : ∀ j, c j ≤ c' j) (hb : c' b = c b) : ∀ n m K, ahead G h n m K y c = some (σ, b) →
    ahead G h n m K y c' = some (σ, b) ∧ ∀ θ, rest G h n m K y c' θ ≤ rest G h n m K y c θ := by
  intro n
  induction n with
  | zero => intro m K h1; simp [ahead] at h1
  | succ n ih =>
    intro m K
    simp only [ahead, rest]
    cases ho : (G.tree (h K)).out (fun j => m j < c j) (fresh m y) with
    | none =>
      intro h1
      have ho' : (G.tree (h K)).out (fun j => m j < c' j) (fresh m y) = none := by
        cases ho' : (G.tree (h K)).out (fun j => m j < c' j) (fresh m y) with
        | none => rfl
        | some i => exact absurd ((Tree.out_none ho i (Tree.out_some ho').1).trans_le (hc i)) (Tree.out_some ho').2
      rw [ho']; exact ih _ _ h1
    | some b' =>
      intro h1
      obtain ⟨rfl, rfl⟩ := Prod.ext_iff.1 (Option.some.inj h1)
      have ho' := Tree.out_mono (C' := fun j => m j < c' j) (fun i hi => lt_of_lt_of_le hi (hc i)) (by simpa [hb] using (Tree.out_some ho).2) ho
      rw [ho']
      exact ⟨rfl, fun θ => add_le_add (Finset.sum_le_sum_of_subset (Finset.erase_subset_erase _ (Finset.monotone_filter_right _ fun j _ hj => (hc j).trans hj)))
        (due_mono hc θ n _ _)⟩

lemma adv_le {t : Tree J Y} {u : J → Y} (hm : ∀ j, m j ≤ c j) (ho : t.out (fun j => m j < c j) u = none) (j : J) : adv t m u j ≤ c j := by
  unfold adv; split_ifs with hj
  · exact Tree.out_none ho j hj
  · exact hm j

/-- Once the new counts cover the first open visit, all that is due was in the rest before. -/
lemma due_le_rest (hc : ∀ j, c j ≤ c' j) (hb : c b < c' b) (θ : Θ) : ∀ n m K, (∀ j, m j ≤ c j) → ahead G h n m K y c = some (σ, b) →
    due G h n m K y c' θ ≤ rest G h n m K y c θ := by
  intro n
  induction n with
  | zero => intro m K _ h1; simp [ahead] at h1
  | succ n ih =>
    intro m K hm
    simp only [ahead, rest, due]
    cases ho : (G.tree (h K)).out (fun j => m j < c j) (fresh m y) with
    | none =>
      intro h1
      rw [open', Finset.filter_eq_empty_iff.2 fun j hj => not_le.2 ((Tree.out_none ho j hj).trans_le (hc j)), Finset.sum_empty, zero_add]
      exact ih _ _ (adv_le hm ho) h1
    | some b' =>
      intro h1
      obtain ⟨rfl, rfl⟩ := Prod.ext_iff.1 (Option.some.inj h1)
      refine add_le_add (Finset.sum_le_sum_of_subset fun j hj => ?_) (due_mono hc θ n _ _)
      obtain ⟨h2, h3⟩ := Finset.mem_filter.1 hj
      refine Finset.mem_erase.2 ⟨fun e => ?_, Finset.mem_filter.2 ⟨h2, (hc j).trans h3⟩⟩
      subst e; exact absurd (h3.trans (hm j)) (not_le.2 hb)

/-- The first open visit depends on nothing beyond `c`. -/
lemma ahead_congr (hy : Agree c y y') : ∀ n m K, ahead G h n m K y c = ahead G h n m K y' c := by
  intro n
  induction n with
  | zero => intro m K; rfl
  | succ n ih =>
    intro m K
    have e : (G.tree (h K)).out (fun j => m j < c j) (fresh m y) = (G.tree (h K)).out (fun j => m j < c j) (fresh m y') :=
      Tree.out_congr fun i hi => hy.fresh hi
    simp only [ahead]; rw [← e]
    cases ho : (G.tree (h K)).out (fun j => m j < c j) (fresh m y) with
    | none =>
      have h1 : ∀ i ∈ (G.tree (h K)).visit (fresh m y), fresh m y i = fresh m y' i := fun i hi => hy.fresh (Tree.out_none ho i hi)
      have h2 : adv (G.tree (h K)) m (fresh m y) = adv (G.tree (h K)) m (fresh m y') := by funext j; unfold adv; rw [Tree.visit_congr h1]
      simp only [Option.elim]; rw [ih, h2, Tree.seen_congr h1]
    | some b => rfl

/-- Every episode visits exactly one target of `clock`. -/
def Clock (G : World Θ J Y Pl) (clock : Finset J) : Prop := ∀ σ u, ((G.tree σ).visit u ∩ clock).card = 1

lemma clock_adv {clock : Finset J} (hk : Clock G clock) (σ : Pl) (m : J → ℕ) (u : J → Y) : ∑ j ∈ clock, adv (G.tree σ) m u j = ∑ j ∈ clock, m j + 1 := by
  simp only [adv, Finset.sum_add_distrib, Finset.sum_ite_mem, Finset.sum_const, smul_eq_mul, mul_one]
  rw [Finset.inter_comm, hk σ u]

/-- While fewer episodes are covered than the competitor plays, some visit of its is open. -/
lemma exists_ahead {clock : Finset J} (hk : Clock G clock) : ∀ n m K, (∀ j, m j ≤ c j) → ∑ j ∈ clock, c j < ∑ j ∈ clock, m j + n →
    ∃ q, ahead G h n m K y c = some q := by
  intro n
  induction n with
  | zero => intro m K hm h1; exact absurd (Finset.sum_le_sum fun j _ => hm j) (not_le.2 h1)
  | succ n ih =>
    intro m K hm h1
    simp only [ahead]
    cases ho : (G.tree (h K)).out (fun j => m j < c j) (fresh m y) with
    | none => exact ih _ _ (adv_le hm ho) (by rw [clock_adv hk]; omega)
    | some b => exact ⟨_, rfl⟩

/-! ### The rule -/

section Main
variable {p : Hist J Y → J → ℝ≥0∞} {s : Hist J Y → J → Pl} {ρ : ℝ≥0∞} {clock : Finset J} {z : Tape J Y N} {H : Hist J Y}

/-- What the rule still owes at the counts `c`. -/
noncomputable def owed (G : World Θ J Y Pl) (h : Hist J Y → Pl) (s : Hist J Y → J → Pl) (H : Hist J Y) (b : J) (c : J → ℕ) (z : Tape J Y N) (θ : Θ) : ℝ≥0∞ :=
  price G (s H b) b θ + ∫⁻ y, rest G h N 0 [] (splice c z y) c θ ∂law G N θ

lemma splice_put {t : Tree J Y} {u u' : J → Y} (hs : t.seen u = t.seen u') (y : Tape J Y N) :
    splice (adv t c u) (put c z u) y = splice (adv t c u') (put c z u') y := by
  obtain ⟨h1, h2⟩ := visit_of_seen hs
  funext p
  simp only [splice, put, adv, ← h1]
  by_cases hp : p.1 ∈ t.visit u
  · simp only [h2 _ hp]
  · simp only [hp, if_false, add_zero]
    split_ifs <;> first | rfl | omega

lemma cover (σ : Pl) (j : J) (θ : Θ) : G.cost σ θ + (1 - G.reach σ j θ) * price G σ j θ ≤ price G σ j θ := by
  have hr : G.reach σ j θ ≤ 1 := prob_le_one
  unfold price
  by_cases h0 : G.reach σ j θ = 0
  · by_cases h1 : G.cost σ θ = 0
    · simp [h1]
    · simp [h0, ENNReal.div_zero h1]
  · have ht : G.reach σ j θ ≠ ∞ := (hr.trans_lt ENNReal.one_lt_top).ne
    calc G.cost σ θ + (1 - G.reach σ j θ) * (G.cost σ θ / G.reach σ j θ)
        = G.reach σ j θ * (G.cost σ θ / G.reach σ j θ) + (1 - G.reach σ j θ) * (G.cost σ θ / G.reach σ j θ) := by rw [ENNReal.mul_div_cancel h0 ht]
      _ ≤ _ := by rw [← add_mul, add_tsub_cancel_of_le hr, one_mul]

lemma skip (σ : Pl) (j : J) (r : ℝ≥0∞) (θ : Θ) : ∫⁻ u, (if j ∈ (G.tree σ).visit u then 0 else r) ∂G.draw θ = (1 - G.reach σ j θ) * r := by
  have e : ∀ u, (if j ∈ (G.tree σ).visit u then 0 else r) = {u | j ∈ (G.tree σ).visit u}ᶜ.indicator (fun _ => r) u := fun u => by
    by_cases hu : j ∈ (G.tree σ).visit u <;> simp [Set.indicator, hu]
  rw [lintegral_congr e, lintegral_indicator_const (Set.to_countable _).measurableSet, prob_compl_eq_one_sub (Set.to_countable _).measurableSet, mul_comm]; rfl

variable (hbest : ∀ H σ j, ∫⁻ θ, G.like H θ * price G (s H j) j θ ∂μ ≤ ∫⁻ θ, G.like H θ * price G σ j θ ∂μ)
  (hρ : ρ ≠ 0) (hshare : ∀ H j, ∫⁻ θ, G.like H θ * price G (s H j) j θ ∂μ ≠ ∞ →
    ∑ i, p H i * ∫⁻ θ, G.like H θ * G.cost (s H i) θ ∂μ ≤ ρ * (p H j * ∫⁻ θ, G.like H θ * G.cost (s H j) θ ∂μ))
  (hp : ∀ H, ∑ i, p H i = 1) (hk : Clock G clock)

include hbest in
/-- After an episode, what is owed at the new counts is covered by what was owed before. -/
lemma owed_le {σ₀ σ' : Pl} {b' : J} (hb : ahead G h N 0 [] z c = some (σ₀, b)) (H : Hist J Y) (σ₁ : Pl) (t : Tree J Y) (u : J → Y)
    (hb' : ahead G h N 0 [] (put c z u) (adv t c u) = some (σ', b')) :
    ∫⁻ θ, G.like H θ * owed G h s H b' (adv t c u) (put c z u) θ ∂μ ≤
      ∫⁻ θ, G.like H θ * ((if b ∈ t.visit u then 0 else price G σ₁ b θ) + ∫⁻ y, rest G h N 0 [] (splice (adv t c u) (put c z u) y) c θ ∂law G N θ) ∂μ := by
  have hc := le_adv t c u
  have hA : ∀ y, ahead G h N 0 [] (splice (adv t c u) (put c z u) y) c = some (σ₀, b) := fun y => by
    rw [← hb]; exact (ahead_congr (fun p hp => (agree_put c z u p hp).trans ((agree_splice _ _ y).mono hc p hp)) N 0 []).symm
  have hA' : ∀ y, ahead G h N 0 [] (splice (adv t c u) (put c z u) y) (adv t c u) = some (σ', b') := fun y => by
    rw [← hb']; exact (ahead_congr (agree_splice _ _ y) N 0 []).symm
  have step : ∀ σ, ∫⁻ θ, G.like H θ * owed G h s H b' (adv t c u) (put c z u) θ ∂μ ≤ ∫⁻ θ, G.like H θ * (price G σ b' θ +
      ∫⁻ y, rest G h N 0 [] (splice (adv t c u) (put c z u) y) (adv t c u) θ ∂law G N θ) ∂μ := fun σ => by
    have hm : ∀ σ, Measurable fun θ => G.like H θ * price G σ b' θ := fun σ => (meas_like H).mul (meas_price G _ _)
    simp only [owed, mul_add]
    rw [lintegral_add_left (hm _), lintegral_add_left (hm _)]
    gcongr ?_ + _
    exact hbest H σ b'
  by_cases hV : b ∈ t.visit u
  · refine (step σ').trans (lintegral_mono fun θ => mul_le_mul_right ?_ _)
    rw [if_pos hV, zero_add]
    calc _ = ∫⁻ y, (price G σ' b' θ + rest G h N 0 [] (splice (adv t c u) (put c z u) y) (adv t c u) θ) ∂law G N θ := by
          rw [lintegral_add_left Measurable.of_discrete, lintegral_const, measure_univ, mul_one]
      _ ≤ _ := lintegral_mono fun y => by
          rw [← due_eq θ N 0 [] (hA' y)]
          exact due_le_rest hc (by simp [adv, hV]) θ N 0 [] (fun _ => Nat.zero_le _) (hA y)
  · have hcb : adv t c u b = c b := by simp [adv, hV]
    have e : b' = b := by
      have h1 := (ahead_stay hc hcb N 0 [] (hA (put c z u))).1
      rw [hA'] at h1; exact (Prod.ext_iff.1 (Option.some.inj h1)).2
    subst e
    refine (step σ₁).trans (lintegral_mono fun θ => mul_le_mul_right ?_ _)
    rw [if_neg hV]
    exact add_le_add le_rfl (lintegral_mono fun y => (ahead_stay hc hcb N 0 [] (hA y)).2 θ)

include hbest hρ hshare hp hk in
/-- The rule's loss from the counts `c` on, against what it owes there. -/
lemma loss_le_owed : ∀ n (c : J → ℕ) (z : Tape J Y N) (H : Hist J Y) (σ₀ : Pl) (b : J), (∀ j, c j + n ≤ N) → ∑ j ∈ clock, c j + n ≤ N →
    ahead G h N 0 [] z c = some (σ₀, b) →
    ∫⁻ θ, G.like H θ * G.loss p s n H θ ∂μ ≤ ρ * ∫⁻ θ, G.like H θ * owed G h s H b c z θ ∂μ := by
  intro n
  induction n with
  | zero => intro c z H σ₀ b _ _ _; simp [World.loss, World.total]
  | succ n ih =>
    intro c z H σ₀ b hc hC hb
    by_cases ht : ∫⁻ θ, G.like H θ * price G (s H b) b θ ∂μ = ∞
    · have h0 : ∫⁻ θ, G.like H θ * owed G h s H b c z θ ∂μ = ∞ :=
        top_unique (ht.symm.le.trans (lintegral_mono fun θ => mul_le_mul_right (le_add_of_nonneg_right zero_le) _))
      rw [h0, ENNReal.mul_top hρ]; exact le_top
    set D : J → (J → Y) → Θ → ℝ≥0∞ := fun i u θ => (if b ∈ (G.tree (s H i)).visit u then 0 else price G (s H b) b θ) +
      ∫⁻ y, rest G h N 0 [] (splice (adv (G.tree (s H i)) c u) (put c z u) y) c θ ∂law G N θ with hD
    have mD : ∀ i u, Measurable (D i u) := fun i u => Measurable.add (by split_ifs; exacts [measurable_const, meas_price G _ _]) (meas_law fun y => meas_rest N 0 [])
    have hcN : ∀ j, c j < N := fun j => by have := hc j; omega
    have h1 : ∀ i, ∫⁻ θ, G.like H θ * ∫⁻ u, G.loss p s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ ∂μ ≤
        ρ * ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ := fun i => by
      have e : ρ * ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ = ∫⁻ θ, G.like H θ * ∫⁻ u, ρ * D i u θ ∂G.draw θ ∂μ := by
        rw [← lintegral_const_mul _ (like_mul H (meas_draw (mD i)))]
        refine lintegral_congr fun θ => ?_
        rw [lintegral_const_mul _ Measurable.of_discrete, mul_left_comm]
      rw [e]
      refine split_le H _ (fun u u' hu => by rw [hu]) (fun u u' hu => ?_) (fun u => meas_loss n _) (fun u => (mD i u).const_mul ρ) fun u => ?_
      · funext θ; simp only [hD, splice_put hu, (visit_of_seen hu).1]
      · have e2 : ∫⁻ θ, G.like (H ++ [(G.tree (s H i)).seen u]) θ * (ρ * D i u θ) ∂μ = ρ * ∫⁻ θ, G.like (H ++ [(G.tree (s H i)).seen u]) θ * D i u θ ∂μ := by
          rw [← lintegral_const_mul _ (like_mul _ (mD i u))]; exact lintegral_congr fun θ => mul_left_comm _ _ _
        rw [e2]
        have h2 : ∑ j ∈ clock, adv (G.tree (s H i)) c u j + n ≤ N := by rw [clock_adv hk]; omega
        have h3 : ∀ j, adv (G.tree (s H i)) c u j + n ≤ N := fun j => by have := hc j; unfold adv; split_ifs <;> omega
        rcases Nat.eq_zero_or_pos n with rfl | hn
        · simp [World.loss, World.total]
        · obtain ⟨⟨σ', b'⟩, hb'⟩ := exists_ahead (G := G) (h := h) (y := put c z u) (c := adv (G.tree (s H i)) c u) hk N 0 [] (fun _ => Nat.zero_le _) (by simp; omega)
          exact (ih _ _ _ σ' b' h3 h2 hb').trans (mul_le_mul_right (owed_le hbest hb _ _ _ u hb') _)
    have h4 : ∀ i, (if i = b then ∫⁻ θ, G.like H θ * G.cost (s H b) θ ∂μ else 0) + ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ ≤
        ∫⁻ θ, G.like H θ * owed G h s H b c z θ ∂μ := fun i => by
      have e : ∀ θ, ∫⁻ u, D i u θ ∂G.draw θ = (1 - G.reach (s H i) b θ) * price G (s H b) b θ + ∫⁻ y, rest G h N 0 [] (splice c z y) c θ ∂law G N θ := fun θ => by
        rw [hD, lintegral_add_left Measurable.of_discrete, skip, resample G θ hcN (G.tree (s H i)) z fun y => rest G h N 0 [] y c θ]
      split_ifs with hi
      · subst hi
        rw [← lintegral_add_left (like_mul H (G.cost_meas _))]
        refine lintegral_mono fun θ => ?_
        rw [e, ← mul_add, ← add_assoc]
        exact mul_le_mul_right (add_le_add (cover _ _ θ) le_rfl) _
      · rw [zero_add]
        refine lintegral_mono fun θ => ?_
        rw [e]
        exact mul_le_mul_right (add_le_add (mul_le_of_le_one_left zero_le tsub_le_self) le_rfl) _
    have e : ∫⁻ θ, G.like H θ * G.loss p s (n + 1) H θ ∂μ = ∑ i, p H i * (∫⁻ θ, G.like H θ * G.cost (s H i) θ ∂μ +
        ∫⁻ θ, G.like H θ * ∫⁻ u, G.loss p s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ ∂μ) := by
      have m1 : ∀ i, Measurable fun θ => G.like H θ * G.cost (s H i) θ := fun i => (meas_like H).mul (G.cost_meas _)
      have m2 : ∀ i, Measurable fun θ => G.like H θ * ∫⁻ u, G.loss p s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ :=
        fun i => (meas_like H).mul (meas_draw fun u => meas_loss n _)
      have m3 : ∀ i, Measurable fun θ => G.like H θ * G.cost (s H i) θ + G.like H θ * ∫⁻ u, G.loss p s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ :=
        fun i => (m1 i).add (m2 i)
      have e3 : ∀ i, p H i * (∫⁻ θ, G.like H θ * G.cost (s H i) θ ∂μ + ∫⁻ θ, G.like H θ * ∫⁻ u, G.loss p s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ ∂μ) =
          ∫⁻ θ, p H i * (G.like H θ * G.cost (s H i) θ + G.like H θ * ∫⁻ u, G.loss p s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ) ∂μ := fun i => by
        rw [lintegral_const_mul _ (m3 i), lintegral_add_left (m1 i)]
      rw [Finset.sum_congr rfl fun i _ => e3 i, ← lintegral_finsetSum _ fun i _ => (m3 i).const_mul _]
      refine lintegral_congr fun θ => ?_
      simp only [World.loss, World.total]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [lintegral_add_left Measurable.of_discrete, lintegral_const, measure_univ, mul_one, ← mul_add, mul_left_comm]
    rw [e]
    calc _ = ∑ i, p H i * ∫⁻ θ, G.like H θ * G.cost (s H i) θ ∂μ + ∑ i, p H i * ∫⁻ θ, G.like H θ * ∫⁻ u, G.loss p s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ ∂μ := by
          simp only [mul_add, Finset.sum_add_distrib]
      _ ≤ ρ * (p H b * ∫⁻ θ, G.like H θ * G.cost (s H b) θ ∂μ) + ∑ i, p H i * (ρ * ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ) :=
          add_le_add (hshare H b ht) (Finset.sum_le_sum fun i _ => mul_le_mul_right (h1 i) _)
      _ = ρ * ∑ i, p H i * ((if i = b then ∫⁻ θ, G.like H θ * G.cost (s H b) θ ∂μ else 0) + ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ) := by
          simp only [mul_add, Finset.sum_add_distrib, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true, Finset.mul_sum]
          congr 1; exact Finset.sum_congr rfl fun i _ => mul_left_comm _ _ _
      _ ≤ ρ * ∑ i, p H i * ∫⁻ θ, G.like H θ * owed G h s H b c z θ ∂μ := mul_le_mul_right (Finset.sum_le_sum fun i _ => mul_le_mul_right (h4 i) _) _
      _ = _ := by rw [← Finset.sum_mul, hp, one_mul]

/-- What is due at the start is the sum over the competitor's episodes of the prices of the visits. -/
lemma due_total (θ : Θ) (w : Hist J Y → Unit → ℝ≥0∞) (hw : ∀ H i, w H i = 1) : ∀ n (m : J → ℕ) (K : Hist J Y) (z : Tape J Y N), (∀ j, m j + n ≤ N) →
    ∫⁻ y, due G h n m K (splice m z y) 0 θ ∂law G N θ =
      G.total (fun σ θ u => ∑ j ∈ (G.tree σ).visit u, price G σ j θ) w (fun H _ => h H) n K θ := by
  intro n
  induction n with
  | zero => intro m K z _; simp [due, World.total]
  | succ n ih =>
    intro m K z hm
    have hmN : ∀ j, m j < N := fun j => by have := hm j; omega
    rw [← resample G θ hmN (G.tree (h K)) z fun y => due G h (n + 1) m K y 0 θ]
    simp only [World.total, Finset.univ_unique, Finset.sum_singleton, hw, one_mul]
    refine lintegral_congr fun u => ?_
    have hf : ∀ (y : Tape J Y N), ∀ j ∈ (G.tree (h K)).visit u, u j = fresh m (splice (adv (G.tree (h K)) m u) (put m z u) y) j := fun y j hj => by
      rw [fresh, dif_pos (hmN j)]; simp [splice, put, adv, hj]
    have e : ∀ y : Tape J Y N, due G h (n + 1) m K (splice (adv (G.tree (h K)) m u) (put m z u) y) 0 θ = ∑ j ∈ (G.tree (h K)).visit u, price G (h K) j θ +
        due G h n (adv (G.tree (h K)) m u) (K ++ [(G.tree (h K)).seen u]) (splice (adv (G.tree (h K)) m u) (put m z u) y) 0 θ := fun y => by
      have e1 := Tree.visit_congr (hf y)
      simp only [due, open', ← e1, ← Tree.seen_congr (hf y)]
      congr 2
      · exact Finset.filter_true_of_mem fun j _ => Nat.zero_le _
      · funext j; simp only [adv, ← e1]
    simp only [e]
    rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one, ih _ _ _ fun j => by have := hm j; unfold adv; split_ifs <;> omega]

/-- Targets an episode under `σ` can visit at all. -/
noncomputable def span (G : World Θ J Y Pl) (σ : Pl) : Finset J := Finset.univ.filter fun j => ∃ u, j ∈ (G.tree σ).visit u

/-- On average over an episode, the prices of its visits add up to its loss once per target it can visit. -/
lemma prices_le (σ : Pl) (θ : Θ) : ∫⁻ u, ∑ j ∈ (G.tree σ).visit u, price G σ j θ ∂G.draw θ ≤ (span G σ).card * G.cost σ θ := by
  have e : ∀ u, ∑ j ∈ (G.tree σ).visit u, price G σ j θ = ∑ j ∈ span G σ, {u | j ∈ (G.tree σ).visit u}.indicator (fun _ => price G σ j θ) u := fun u => by
    simp only [Set.indicator, Set.mem_setOf_eq]
    rw [← Finset.sum_filter]
    refine Finset.sum_congr (Finset.ext fun j => ?_) fun _ _ => rfl
    simp only [span, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun hj => ⟨⟨u, hj⟩, hj⟩, fun hj => hj.2⟩
  rw [lintegral_congr e, lintegral_finsetSum _ fun _ _ => Measurable.of_discrete, ← nsmul_eq_mul]
  refine Finset.sum_le_card_nsmul _ _ _ fun j _ => ?_
  rw [lintegral_indicator_const (Set.to_countable _).measurableSet, mul_comm]
  exact ENNReal.mul_div_le

lemma total_le {r : ℝ≥0∞} {q q' : Pl → Θ → (J → Y) → ℝ≥0∞} (θ : Θ) (hq : ∀ σ, ∫⁻ u, q σ θ u ∂G.draw θ ≤ r * ∫⁻ u, q' σ θ u ∂G.draw θ)
    {w : Hist J Y → I → ℝ≥0∞} {s : Hist J Y → I → Pl} : ∀ n H, G.total q w s n H θ ≤ r * G.total q' w s n H θ
  | 0, _ => by simp [World.total]
  | n + 1, H => by
    simp only [World.total, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [lintegral_add_left Measurable.of_discrete, lintegral_add_left Measurable.of_discrete, mul_left_comm r, mul_add r]
    refine mul_le_mul_right (add_le_add (hq _) ?_) _
    rw [← lintegral_const_mul _ Measurable.of_discrete]
    exact lintegral_mono fun u => total_le θ hq n _

include hbest hρ hshare hp hk in
/-- Against a competitor that draws no lots. -/
theorem loss_le_plain {r : ℕ} (hr : ∀ σ, (span G σ).card ≤ r) (n : ℕ) :
    ∫⁻ θ, G.loss p s n [] θ ∂μ ≤ ρ * r * ∫⁻ θ, G.loss (fun _ (_ : Unit) => 1) (fun H _ => h H) n [] θ ∂μ := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [World.loss, World.total]
  let z : Tape J Y n := fun _ => default
  have hl : ∀ θ, G.like [] θ = 1 := fun θ => rfl
  obtain ⟨⟨σ₀, b⟩, hb⟩ := exists_ahead (G := G) (h := h) (y := z) (c := 0) hk n 0 [] (fun _ => le_rfl) (by simpa using hn)
  have h1 := loss_le_owed (N := n) hbest hρ hshare hp hk n 0 z [] σ₀ b (by simp) (by simp) hb
  simp only [hl, one_mul] at h1
  rw [mul_assoc]
  refine h1.trans (mul_le_mul_right ?_ _)
  have hA : ∀ y, ahead G h n 0 [] (splice 0 z y) 0 = some (σ₀, b) := fun y => by rw [← hb]; exact (ahead_congr (agree_splice _ _ y) n 0 []).symm
  have h2 : ∫⁻ θ, owed G h s [] b 0 z θ ∂μ ≤ ∫⁻ θ, ∫⁻ y, due G h n 0 [] (splice 0 z y) 0 θ ∂law G n θ ∂μ := by
    have h3 := hbest [] σ₀ b
    simp only [hl, one_mul] at h3
    have e : ∀ θ, ∫⁻ y, due G h n 0 [] (splice 0 z y) 0 θ ∂law G n θ = price G σ₀ b θ + ∫⁻ y, rest G h n 0 [] (splice 0 z y) 0 θ ∂law G n θ := fun θ => by
      rw [lintegral_congr fun y => due_eq θ n 0 [] (hA y), lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one]
    simp only [e, owed]
    rw [lintegral_add_left (meas_price G _ _), lintegral_add_left (meas_price G _ _)]
    exact add_le_add h3 le_rfl
  refine h2.trans ?_
  rw [← lintegral_const_mul _ (meas_loss n [])]
  refine lintegral_mono fun θ => ?_
  rw [due_total θ (fun _ _ => 1) (fun _ _ => rfl) n 0 [] z (by simp)]
  refine total_le θ (fun σ => ?_) n []
  rw [lintegral_const, measure_univ, mul_one]
  exact (prices_le σ θ).trans (mul_le_mul_left (by exact_mod_cast hr σ) _)

end Main

/-! ### Agents without draws -/

/-- Loss of an agent that takes plan `h H` after history `H`. -/
noncomputable def plain (G : World Θ J Y Pl) (h : Hist J Y → Pl) : ℕ → Hist J Y → Θ → ℝ≥0∞ := G.loss (fun _ (_ : Unit) => 1) fun H _ => h H

/-- Loss of plan `σ` now and of the agent `w`, `s` in the `n` episodes after it, weighed by the chance of the history. -/
noncomputable def look (G : World Θ J Y Pl) (μ : Measure Θ) (w : Hist J Y → I → ℝ≥0∞) (s : Hist J Y → I → Pl) (n : ℕ) (H : Hist J Y) (σ : Pl) : ℝ≥0∞ :=
  ∫⁻ θ, G.like H θ * (G.cost σ θ + ∫⁻ u, G.loss w s n (H ++ [(G.tree σ).seen u]) θ ∂G.draw θ) ∂μ

section Look
variable {w : Hist J Y → I → ℝ≥0∞} {s : Hist J Y → I → Pl}

lemma loss_look (n : ℕ) (H : Hist J Y) : ∫⁻ θ, G.like H θ * G.loss w s (n + 1) H θ ∂μ = ∑ i, w H i * look G μ w s n H (s H i) := by
  have m : ∀ i, Measurable fun θ => G.like H θ * (G.cost (s H i) θ + ∫⁻ u, G.loss w s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ) :=
    fun i => like_mul H ((G.cost_meas _).add (meas_draw fun u => meas_loss n _))
  simp only [look]
  rw [Finset.sum_congr rfl fun i _ => (lintegral_const_mul (w H i) (m i)).symm, ← lintegral_finsetSum _ fun i _ => (m i).const_mul _]
  refine lintegral_congr fun θ => ?_
  simp only [World.loss, World.total]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [lintegral_add_left Measurable.of_discrete, lintegral_const, measure_univ, mul_one, mul_left_comm]

/-- An agent that at every episode does at least as well as each choice of another agent, if the other plays on, loses no more than the other. -/
lemma improve (hw : ∀ H, ∑ i, w H i = 1) {h : Hist J Y → Pl} {N : ℕ}
    (hh : ∀ n H, H.length + (n + 1) = N → ∀ i, look G μ w s n H (h H) ≤ look G μ w s n H (s H i)) :
    ∀ n H, H.length + n = N → ∫⁻ θ, G.like H θ * plain G h n H θ ∂μ ≤ ∫⁻ θ, G.like H θ * G.loss w s n H θ ∂μ := by
  intro n
  induction n with
  | zero => intro H _; simp [plain, World.loss, World.total]
  | succ n ih =>
    intro H hH
    have h1 : look G μ (fun _ (_ : Unit) => 1) (fun H _ => h H) n H (h H) ≤ look G μ w s n H (h H) := by
      simp only [look, mul_add]
      rw [lintegral_add_left (like_mul H (G.cost_meas _)), lintegral_add_left (like_mul H (G.cost_meas _))]
      refine add_le_add le_rfl (split_le H _ (fun u u' hu => by rw [hu]) (fun u u' hu => by rw [hu]) (fun u => meas_loss n _) (fun u => meas_loss n _) fun u => ?_)
      exact ih _ (by simp; omega)
    rw [plain, loss_look, loss_look, Fintype.sum_unique, one_mul]
    calc _ ≤ look G μ w s n H (h H) := h1
      _ = ∑ i, w H i * look G μ w s n H (h H) := by rw [← Finset.sum_mul, hw, one_mul]
      _ ≤ _ := Finset.sum_le_sum fun i _ => mul_le_mul_right (hh n H hH i) _

/-- Drawing lots does not help: some agent without draws loses no more. -/
lemma exists_plain (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) : ∃ h : Hist J Y → Pl, ∫⁻ θ, plain G h N [] θ ∂μ ≤ ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  have hI : Nonempty I := by
    by_contra hI; rw [not_nonempty_iff] at hI
    simpa using hw []
  choose f hf using fun H : Hist J Y => Finite.exists_min fun i => look G μ w s (N - H.length - 1) H (s H i)
  refine ⟨fun H => s H (f H), ?_⟩
  have := improve (G := G) (μ := μ) (s := s) hw (h := fun H => s H (f H)) (N := N) (fun n H hH i => by
    have := hf H i; rwa [show N - H.length - 1 = n by omega] at this) N [] (by simp)
  simpa [World.like] using this

end Look

/-! ### The rule as a function of what is believed -/

/-- A rule that reads only the belief `ν` about the world. For each target `j` it knows a plan `s ν j` with the least expected loss per chance of a
visit to `j`. It draws a target with chances `p ν`. `share`: the expected loss of a draw is at most `ρ` times the part that target `j` carries, for every `j` whose least price is finite. A target
whose least expected price is infinite needs no share. -/
structure Draw (G : World Θ J Y Pl) (ρ : ℝ≥0∞) where
  p : Measure Θ → J → ℝ≥0∞
  s : Measure Θ → J → Pl
  pos : ρ ≠ 0
  sum : ∀ ν, ∑ i, p ν i = 1
  best : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] (σ : Pl) (j : J), ∫⁻ θ, price G (s ν j) j θ ∂ν ≤ ∫⁻ θ, price G σ j θ ∂ν
  share : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] (j : J), ∫⁻ θ, price G (s ν j) j θ ∂ν ≠ ∞ → ∑ i, p ν i * ∫⁻ θ, G.cost (s ν i) θ ∂ν ≤ ρ * (p ν j * ∫⁻ θ, G.cost (s ν j) θ ∂ν)

/-- The rule never draws a target whose least price is infinite, unless all are. -/
def Draw.Tidy {ρ : ℝ≥0∞} (D : Draw G ρ) : Prop := ∀ (ν : Measure Θ) [IsProbabilityMeasure ν], (∃ j, ∫⁻ θ, price G (D.s ν j) j θ ∂ν ≠ ∞) →
  ∀ j, ∫⁻ θ, price G (D.s ν j) j θ ∂ν = ∞ → D.p ν j = 0

/-- Expected loss of the rule over `n` episodes that start from the prior `μ`, in world `θ`. -/
noncomputable def Draw.loss {ρ : ℝ≥0∞} (D : Draw G ρ) (μ : Measure Θ) : ℕ → Hist J Y → Θ → ℝ≥0∞ :=
  G.loss (fun H => D.p (G.belief μ H)) fun H => D.s (G.belief μ H)

lemma like_le (H : Hist J Y) (θ : Θ) : G.like H θ ≤ 1 := by
  induction H using List.reverseRecOn with
  | nil => exact le_rfl
  | append_singleton H o ih =>
    rw [like_append]
    refine mul_le_one' ih (Finset.prod_le_one' fun j _ => ?_)
    cases o j with
    | none => exact le_rfl
    | some y => exact prob_le_one

lemma belief_lintegral (H : Hist J Y) {f : Θ → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ θ, f θ ∂G.belief μ H = (∫⁻ θ, G.like H θ ∂μ)⁻¹ * ∫⁻ θ, G.like H θ * f θ ∂μ := by
  rw [World.belief, lintegral_smul_measure, lintegral_withDensity_eq_lintegral_mul _ (meas_like H) hf, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
  rfl

variable [IsProbabilityMeasure μ]

/-- An inequality between expectations under the belief carries over to averages weighed by the chance of the history. -/
lemma of_belief (H : Hist J Y) {f g : Θ → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g)
    (h : IsProbabilityMeasure (G.belief μ H) → ∫⁻ θ, f θ ∂G.belief μ H ≤ ∫⁻ θ, g θ ∂G.belief μ H) : ∫⁻ θ, G.like H θ * f θ ∂μ ≤ ∫⁻ θ, G.like H θ * g θ ∂μ := by
  have ht : ∫⁻ θ, G.like H θ ∂μ ≠ ∞ := by
    refine ((lintegral_mono fun θ => like_le (G := G) H θ).trans_lt ?_).ne
    simp
  by_cases h0 : ∫⁻ θ, G.like H θ ∂μ = 0
  · have h1 := (lintegral_eq_zero_iff (meas_like H)).1 h0
    have : ∫⁻ θ, G.like H θ * f θ ∂μ = 0 := by
      rw [lintegral_eq_zero_iff (like_mul H hf)]; filter_upwards [h1] with θ hθ; simp [hθ]
    rw [this]; exact zero_le
  · have hP : IsProbabilityMeasure (G.belief μ H) := ⟨by
      have := belief_lintegral (G := G) (μ := μ) H (f := fun _ => 1) measurable_const
      simp only [lintegral_const, one_mul, mul_one] at this
      rw [this, ENNReal.inv_mul_cancel h0 ht]⟩
    have h1 := h hP
    rw [belief_lintegral H hf, belief_lintegral H hg] at h1
    exact (ENNReal.mul_le_mul_iff_right (ENNReal.inv_ne_zero.2 ht) (ENNReal.inv_ne_top.2 h0)).1 h1

lemma belief_ne_top {H : Hist J Y} (hP : IsProbabilityMeasure (G.belief μ H)) {f : Θ → ℝ≥0∞} (hf : Measurable f) (h : ∫⁻ θ, G.like H θ * f θ ∂μ ≠ ∞) :
    ∫⁻ θ, f θ ∂G.belief μ H ≠ ∞ := by
  rw [belief_lintegral H hf]
  refine ENNReal.mul_ne_top (ENNReal.inv_ne_top.2 fun h0 => ?_) h
  have := belief_lintegral (G := G) (μ := μ) H (f := fun _ => 1) measurable_const
  simp [h0] at this

variable {ρ : ℝ≥0∞} {clock : Finset J} {r : ℕ}

/-- The rule loses at most `ρ * r` times what any other agent loses. `w`, `s`: any agent, with draws, that may use the whole history and the number of
episodes. `r`: the most targets that one plan can visit at all. -/
theorem target_ratio (D : Draw G ρ) (hk : Clock G clock) (hr : ∀ σ, (span G σ).card ≤ r) {w : Hist J Y → I → ℝ≥0∞} (hw : ∀ H, ∑ i, w H i = 1)
    (s : Hist J Y → I → Pl) (N : ℕ) : ∫⁻ θ, D.loss μ N [] θ ∂μ ≤ ρ * r * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  obtain ⟨h, hh⟩ := exists_plain (G := G) (μ := μ) (s := s) hw N
  refine (loss_le_plain (h := h) (fun H σ j => ?_) D.pos (fun H j ht => ?_) (fun H => D.sum _) hk hr N).trans (mul_le_mul_right hh _)
  · exact of_belief H (meas_price G _ _) (meas_price G _ _) fun _ => D.best _ σ j
  · have h1 : ∀ (a : J → ℝ≥0∞), Measurable fun θ => ∑ i, a i * G.cost (D.s (G.belief μ H) i) θ := fun a => Finset.measurable_sum _ fun i _ => (G.cost_meas _).const_mul _
    have h2 := of_belief (G := G) (μ := μ) H (f := fun θ => ∑ i, D.p (G.belief μ H) i * G.cost (D.s (G.belief μ H) i) θ)
      (g := fun θ => ρ * (D.p (G.belief μ H) j * G.cost (D.s (G.belief μ H) j) θ)) (h1 _) (((G.cost_meas _).const_mul _).const_mul _) fun hP => by
        rw [lintegral_finsetSum _ fun i _ => (G.cost_meas _).const_mul _, lintegral_const_mul _ ((G.cost_meas _).const_mul _), lintegral_const_mul _ (G.cost_meas _)]
        simp only [lintegral_const_mul _ (G.cost_meas _)]
        exact D.share _ j (belief_ne_top hP (meas_price G _ _) ht)
    have m : ∀ i, Measurable fun θ => G.like H θ * G.cost (D.s (G.belief μ H) i) θ := fun i => like_mul H (G.cost_meas _)
    calc _ = ∫⁻ θ, G.like H θ * ∑ i, D.p (G.belief μ H) i * G.cost (D.s (G.belief μ H) i) θ ∂μ := by
          simp only [Finset.mul_sum, mul_left_comm (G.like H _)]
          rw [lintegral_finsetSum _ fun i _ => (m i).const_mul _]
          exact Finset.sum_congr rfl fun i _ => (lintegral_const_mul _ (m i)).symm
      _ ≤ _ := h2
      _ = _ := by
          simp only [mul_left_comm (G.like H _)]
          rw [lintegral_const_mul _ ((m j).const_mul _), lintegral_const_mul _ (m j)]

/-- The same bound for an agent without draws that takes a plan with the least loss now plus loss of the rule in the episodes left. -/
theorem lookahead_ratio (D : Draw G ρ) (hk : Clock G clock) (hr : ∀ σ, (span G σ).card ≤ r) {w : Hist J Y → I → ℝ≥0∞} (hw : ∀ H, ∑ i, w H i = 1)
    (s : Hist J Y → I → Pl) {N : ℕ} {h : Hist J Y → Pl} (hh : ∀ n H, H.length + (n + 1) = N → ∀ σ,
      look G μ (fun H => D.p (G.belief μ H)) (fun H => D.s (G.belief μ H)) n H (h H) ≤ look G μ (fun H => D.p (G.belief μ H)) (fun H => D.s (G.belief μ H)) n H σ) :
    ∫⁻ θ, plain G h N [] θ ∂μ ≤ ρ * r * ∫⁻ θ, G.loss w s N [] θ ∂μ := by
  refine le_trans ?_ (target_ratio D hk hr hw s N)
  have := improve (G := G) (μ := μ) (fun H => D.sum _) (h := h) (N := N) (fun n H hH i => hh n H hH _) N [] (by simp)
  simpa [World.like, Draw.loss] using this

/-- Chances proportional to `1 / l`, or all on one entry with `l = 0`. Entries with `l = ∞` get none. -/
lemma exists_chances' (l : J → ℝ≥0∞) (hl : ∃ j, l j ≠ ∞) : ∃ p : J → ℝ≥0∞, ∑ i, p i = 1 ∧ (∀ j, l j = ∞ → p j = 0) ∧
    ∀ j, l j ≠ ∞ → ∑ i, p i * l i ≤ Fintype.card J * (p j * l j) := by
  by_cases h : ∃ j, l j = 0
  · obtain ⟨j, hj⟩ := h
    refine ⟨fun i => if i = j then 1 else 0, by simp, fun i hi => ?_, fun i _ => ?_⟩
    · exact if_neg fun e => by rw [e, hj] at hi; exact ENNReal.zero_ne_top hi
    · simp [hj]
  · push Not at h
    have h0 : ∑ i, (l i)⁻¹ ≠ 0 := by
      obtain ⟨j, hj⟩ := hl
      exact fun e => ENNReal.inv_ne_zero.2 hj (Finset.sum_eq_zero_iff.1 e j (Finset.mem_univ j))
    have h1 : ∑ i, (l i)⁻¹ ≠ ∞ := ENNReal.sum_ne_top.2 fun i _ => ENNReal.inv_ne_top.2 (h i)
    have e : ∀ i, l i ≠ ∞ → (l i)⁻¹ / (∑ i, (l i)⁻¹) * l i = (∑ i, (l i)⁻¹)⁻¹ := fun i hi => by
      rw [div_eq_mul_inv, mul_right_comm, ENNReal.inv_mul_cancel (h i) hi, one_mul]
    have e' : ∀ i, (l i)⁻¹ / (∑ i, (l i)⁻¹) * l i ≤ (∑ i, (l i)⁻¹)⁻¹ := fun i => by
      by_cases hi : l i = ∞
      · simp [hi]
      · exact (e i hi).le
    refine ⟨fun i => (l i)⁻¹ / ∑ i, (l i)⁻¹, ?_, fun j hj => by simp [hj], fun j hj => ?_⟩
    · simp only [div_eq_mul_inv]; rw [← Finset.sum_mul, ENNReal.mul_inv_cancel h0 h1]
    · dsimp only
      rw [e j hj]; exact (Finset.sum_le_card_nsmul _ _ _ fun i _ => e' i).trans (by simp)

lemma exists_chances [Nonempty J] (l : J → ℝ≥0∞) (hl : ∀ j, l j ≠ ∞) : ∃ p : J → ℝ≥0∞, ∑ i, p i = 1 ∧ ∀ j, ∑ i, p i * l i ≤ Fintype.card J * (p j * l j) := by
  obtain ⟨p, h1, -, h2⟩ := exists_chances' l ⟨Classical.arbitrary J, hl _⟩
  exact ⟨p, h1, fun j => h2 j (hl j)⟩

/-- Chances proportional to `1 / l` over the entries with property `F`, if there are any. -/
lemma exists_chances_on [Nonempty J] (F : J → Prop) (l : J → ℝ≥0∞) (hl : ∀ j, l j ≠ ∞) : ∃ p : J → ℝ≥0∞, ∑ i, p i = 1 ∧ ((∃ j, F j) → ∀ j, ¬ F j → p j = 0) ∧
    ∀ j, F j → ∑ i, p i * l i ≤ Fintype.card J * (p j * l j) := by
  by_cases hF : ∃ j, F j
  · obtain ⟨j0, hj0⟩ := hF
    obtain ⟨p, h1, h2, h3⟩ := exists_chances' (fun j => if F j then l j else ∞) ⟨j0, by simp only [if_pos hj0]; exact hl _⟩
    have h0 : ∀ j, ¬ F j → p j = 0 := fun j hj => h2 j (if_neg hj)
    refine ⟨p, h1, fun _ => h0, fun j hj => ?_⟩
    have h4 := h3 j (by simp only [if_pos hj]; exact hl _)
    simp only [if_pos hj] at h4
    refine le_trans (le_of_eq (Finset.sum_congr rfl fun i _ => ?_)) h4
    by_cases hi : F i
    · rw [if_pos hi]
    · rw [h0 i hi, zero_mul, zero_mul]
  · obtain ⟨p, h1, -⟩ := exists_chances l hl
    exact ⟨p, h1, fun h => absurd h hF, fun j hj => absurd ⟨j, hj⟩ hF⟩

/-- With finitely many plans and bounded loss there is such a rule with `ρ` the number of targets. It draws no target of infinite least price while there is another. -/
theorem exists_draw [Finite Pl] [Nonempty Pl] [Nonempty J] {B : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) : ∃ D : Draw G (Fintype.card J), D.Tidy := by
  choose s hs using fun (ν : Measure Θ) (j : J) => Finite.exists_min fun σ => ∫⁻ θ, price G σ j θ ∂ν
  have h : ∀ ν : Measure Θ, ∃ p : J → ℝ≥0∞, ∑ i, p i = 1 ∧ (IsProbabilityMeasure ν → ((∃ j, ∫⁻ θ, price G (s ν j) j θ ∂ν ≠ ∞) → ∀ j, ∫⁻ θ, price G (s ν j) j θ ∂ν = ∞ → p j = 0) ∧
      ∀ j, ∫⁻ θ, price G (s ν j) j θ ∂ν ≠ ∞ → ∑ i, p i * ∫⁻ θ, G.cost (s ν i) θ ∂ν ≤ Fintype.card J * (p j * ∫⁻ θ, G.cost (s ν j) θ ∂ν)) := fun ν => by
    by_cases hν : IsProbabilityMeasure ν
    · obtain ⟨p, h1, h2, h3⟩ := exists_chances_on (fun j => ∫⁻ θ, price G (s ν j) j θ ∂ν ≠ ∞) (fun j => ∫⁻ θ, G.cost (s ν j) θ ∂ν) fun j => by
        refine ((lintegral_mono fun θ => hc (s ν j) θ).trans_lt ?_).ne
        simpa using hB.lt_top
      exact ⟨p, h1, fun _ => ⟨fun he j hj => h2 he j (not_not.2 hj), h3⟩⟩
    · obtain ⟨j⟩ := ‹Nonempty J›
      exact ⟨fun i => if i = j then 1 else 0, by simp, fun h => absurd h hν⟩
  choose p hp using h
  exact ⟨⟨p, s, by simp, fun ν => (hp ν).1, fun ν _ σ j => hs ν j σ, fun ν hν j => ((hp ν).2 hν).2 j⟩, fun ν hν => ((hp ν).2 hν).1⟩

/-! ### One visit per episode -/

variable {A : Type*} [Fintype A] [DecidableEq A]

/-- Every episode is one try of a behaviour `a`, whose outcome comes from source `src a`. Sources share the unknown world in any way. -/
def tries (lik : J → Kernel Θ Y) [h : ∀ j, IsMarkovKernel (lik j)] (src : A → J) (cost : A → Θ → ℝ≥0∞) (hc : ∀ a, Measurable (cost a)) : World Θ J Y A :=
  ⟨lik, h, fun a => .ask (src a) fun _ => .stop, cost, hc⟩

/-- Then the factor is the number of sources, however many behaviours there are. With a source for each behaviour it is the number of behaviours. -/
theorem tries_ratio [Nonempty J] [Nonempty A] (lik : J → Kernel Θ Y) [∀ j, IsMarkovKernel (lik j)] (src : A → J) (cost : A → Θ → ℝ≥0∞) (hc : ∀ a, Measurable (cost a))
    {B : ℝ≥0∞} (hB : B ≠ ∞) (hb : ∀ a θ, cost a θ ≤ B) : ∃ D : Draw (tries lik src cost hc) (Fintype.card J), D.Tidy ∧
      ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → A) (N : ℕ),
      ∫⁻ θ, D.loss μ N [] θ ∂μ ≤ Fintype.card J * ∫⁻ θ, (tries lik src cost hc).loss w s N [] θ ∂μ := by
  obtain ⟨D, hD⟩ := exists_draw (G := tries lik src cost hc) hB hb
  have hv : ∀ σ u, ((tries lik src cost hc).tree σ).visit u = {src σ} := fun σ u => rfl
  refine ⟨D, hD, fun μ _ I _ w hw s N => ?_⟩
  have h := target_ratio (μ := μ) (r := 1) (clock := Finset.univ) D (fun σ u => by simp [hv]) (fun σ => ?_) hw s N
  · rwa [Nat.cast_one, mul_one] at h
  · refine (Finset.card_le_card (t := {src σ}) fun j hj => ?_).trans (by simp)
    obtain ⟨u, hu⟩ := (Finset.mem_filter.1 hj).2
    rwa [hv] at hu

/-! ### Episodic decision problems with unknown transitions and pay -/

section Mdp
variable {S A M : Type*} [Fintype S] [Fintype A] [Fintype M] {T : ℕ}

/-- Visits from step list `l` on, in state `x` with episode memory `m`, for a plan that acts by step, episode memory and state. -/
def steps (nxt : Y → S) (upd : M → S → A → Y → M) (σ : Fin T → M → S → A) : List (Fin T) → M → S → Tree (Option (Fin T × S × A)) Y
  | [], _, _ => .stop
  | t :: l, m, x => .ask (some (t, x, σ t m x)) fun y => steps nxt upd σ l (upd m x (σ t m x) y) (nxt y)

/-- An episodic problem. The world `θ` fixes the law `lik none θ` of the first state and, for each step, state and action, the law of the outcome. `nxt` reads the next
state off an outcome and `pay` the pay. A plan acts by step, state and an episode memory with values in `M`, which starts as `m0` of the first outcome and which `upd` updates. With one value of the
memory these are the plans that act by step and state. -/
noncomputable def mdpTree (nxt : Y → S) (upd : M → S → A → Y → M) (m0 : Y → M) (σ : Fin T → M → S → A) : Tree (Option (Fin T × S × A)) Y :=
  .ask none fun y => steps nxt upd σ (List.finRange T) (m0 y) (nxt y)

variable [DecidableEq S] [DecidableEq A] (lik : Option (Fin T × S × A) → Kernel Θ Y) [∀ j, IsMarkovKernel (lik j)] (nxt : Y → S) (upd : M → S → A → Y → M) (m0 : Y → M)
  (pay : Y → ℝ≥0∞)

/-- Expected pay of one episode under plan `σ` in world `θ`. -/
noncomputable def ret (σ : Fin T → M → S → A) (θ : Θ) : ℝ≥0∞ :=
  ∫⁻ u, ∑ j ∈ (mdpTree nxt upd m0 σ).visit u, pay (u j) ∂Measure.pi fun j => lik j θ

lemma meas_ret (σ : Fin T → M → S → A) : Measurable (ret lik nxt upd m0 pay σ) := by
  let G : World Θ (Option (Fin T × S × A)) Y Unit := ⟨lik, inferInstance, fun _ => .stop, fun _ _ => 0, fun _ => measurable_const⟩
  exact meas_draw (G := G) (f := fun u _ => ∑ j ∈ (mdpTree nxt upd m0 σ).visit u, pay (u j)) fun u => measurable_const

/-- Its loss is the pay of the best plan for the world minus the pay of the plan. -/
noncomputable def mdp : World Θ (Option (Fin T × S × A)) Y (Fin T → M → S → A) where
  lik := lik
  markov := inferInstance
  tree := mdpTree nxt upd m0
  cost σ θ := (⨆ σ', ret lik nxt upd m0 pay σ' θ) - ret lik nxt upd m0 pay σ θ
  cost_meas σ := (Measurable.iSup fun σ' => meas_ret lik nxt upd m0 pay σ').sub (meas_ret lik nxt upd m0 pay σ)

lemma steps_visit (σ : Fin T → M → S → A) (u : Option (Fin T × S × A) → Y) : ∀ l m x, ∀ j ∈ (steps nxt upd σ l m x).visit u, ∃ t m x, j = some (t, x, σ t m x)
  | [], _, _ => by simp [steps, Tree.visit]
  | t :: l, m, x => by
    intro j hj
    rcases Finset.mem_insert.1 hj with rfl | hj
    · exact ⟨t, m, x, rfl⟩
    · exact steps_visit σ u l _ _ j hj

lemma mdp_clock : Clock (mdp lik nxt upd m0 pay) {none} := fun σ u => by
  have h : none ∈ (mdpTree nxt upd m0 σ).visit u := Finset.mem_insert_self _ _
  rw [show ((mdp lik nxt upd m0 pay).tree σ).visit u = (mdpTree nxt upd m0 σ).visit u from rfl, Finset.inter_singleton_of_mem h, Finset.card_singleton]

lemma mdp_visit (σ : Fin T → M → S → A) (u) (j) (hj : j ∈ (mdpTree nxt upd m0 σ).visit u) : j = none ∨ ∃ t m x, j = some (t, x, σ t m x) := by
  rcases Finset.mem_insert.1 hj with h | h
  · exact Or.inl h
  · exact Or.inr (steps_visit nxt upd σ u _ _ _ j h)

lemma ret_le {B : ℝ≥0∞} (hpay : ∀ y, pay y ≤ B) (σ : Fin T → M → S → A) (θ : Θ) :
    ret lik nxt upd m0 pay σ θ ≤ Fintype.card (Option (Fin T × S × A)) * B := by
  have h : ∀ u : Option (Fin T × S × A) → Y, ∑ j ∈ (mdpTree nxt upd m0 σ).visit u, pay (u j) ≤ Fintype.card (Option (Fin T × S × A)) * B := fun u =>
    (Finset.sum_le_sum_of_subset (Finset.subset_univ _)).trans ((Finset.sum_le_sum fun j _ => hpay (u j)).trans (by simp))
  exact (lintegral_mono h).trans (by simp)

variable [Nonempty A] {B : ℝ≥0∞}

lemma mdp_draw (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) : ∃ D : Draw (mdp lik nxt upd m0 pay) (1 + T * Fintype.card S * Fintype.card A : ℕ), D.Tidy := by
  have h := exists_draw (G := mdp lik nxt upd m0 pay) (B := Fintype.card (Option (Fin T × S × A)) * B) (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) hB)
    fun σ θ => tsub_le_self.trans (iSup_le fun σ' => ret_le lik nxt upd m0 pay hpay σ' θ)
  rwa [show Fintype.card (Option (Fin T × S × A)) = 1 + T * Fintype.card S * Fintype.card A by simp; ring] at h

/-- Unknown first state, transitions and pay, `T` steps, any prior over worlds. Some rule that reads only the belief loses at most `(1 + T S A)²` times
what any agent loses that chooses a plan per episode from everything seen in earlier episodes. A plan may also react to an episode memory, which sees every outcome of the
episode, the first included. -/
theorem mdp_ratio (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) : ∃ D : Draw (mdp lik nxt upd m0 pay) (1 + T * Fintype.card S * Fintype.card A : ℕ), D.Tidy ∧
    ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist (Option (Fin T × S × A)) Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist (Option (Fin T × S × A)) Y → I → Fin T → M → S → A) (N : ℕ),
      ∫⁻ θ, D.loss μ N [] θ ∂μ ≤ ((1 + T * Fintype.card S * Fintype.card A) ^ 2 : ℕ) * ∫⁻ θ, (mdp lik nxt upd m0 pay).loss w s N [] θ ∂μ := by
  obtain ⟨D, hD⟩ := mdp_draw lik nxt upd m0 pay hB hpay
  refine ⟨D, hD, fun μ _ I _ w hw s N => ?_⟩
  have h := target_ratio (μ := μ) (r := 1 + T * Fintype.card S * Fintype.card A) D (mdp_clock lik nxt upd m0 pay)
    (fun σ => (Finset.card_le_univ _).trans (le_of_eq (by rw [Fintype.card_option, Fintype.card_prod, Fintype.card_prod, Fintype.card_fin]; ring))) hw s N
  rwa [← Nat.cast_mul, ← sq] at h

/-- The same factor without draws, for plans with the least expected loss now plus loss of such a rule `D` in the episodes left. -/
theorem mdp_lookahead_ratio (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) : ∃ D : Draw (mdp lik nxt upd m0 pay) (1 + T * Fintype.card S * Fintype.card A : ℕ), D.Tidy ∧
    ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist (Option (Fin T × S × A)) Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist (Option (Fin T × S × A)) Y → I → Fin T → M → S → A) (N : ℕ)
      (h : Hist (Option (Fin T × S × A)) Y → Fin T → M → S → A) (_ : ∀ n H, H.length + (n + 1) = N → ∀ σ,
        look (mdp lik nxt upd m0 pay) μ (fun H => D.p ((mdp lik nxt upd m0 pay).belief μ H)) (fun H => D.s ((mdp lik nxt upd m0 pay).belief μ H)) n H (h H) ≤
          look (mdp lik nxt upd m0 pay) μ (fun H => D.p ((mdp lik nxt upd m0 pay).belief μ H)) (fun H => D.s ((mdp lik nxt upd m0 pay).belief μ H)) n H σ),
      ∫⁻ θ, plain (mdp lik nxt upd m0 pay) h N [] θ ∂μ ≤ ((1 + T * Fintype.card S * Fintype.card A) ^ 2 : ℕ) * ∫⁻ θ, (mdp lik nxt upd m0 pay).loss w s N [] θ ∂μ := by
  obtain ⟨D, hD⟩ := mdp_draw lik nxt upd m0 pay hB hpay
  refine ⟨D, hD, fun μ _ I _ w hw s N h hh => ?_⟩
  have h := lookahead_ratio (μ := μ) (r := 1 + T * Fintype.card S * Fintype.card A) D (mdp_clock lik nxt upd m0 pay)
    (fun σ => (Finset.card_le_univ _).trans (le_of_eq (by rw [Fintype.card_option, Fintype.card_prod, Fintype.card_prod, Fintype.card_fin]; ring))) hw s hh
  rwa [← Nat.cast_mul, ← sq] at h

/-- For plans that act by step and state the factor is `(1 + T S A) (1 + T S)`. -/
theorem markov_ratio (nxt : Y → S) (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) :
    ∃ D : Draw (mdp lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay) (1 + T * Fintype.card S * Fintype.card A : ℕ), D.Tidy ∧
    ∀ (μ : Measure Θ) [IsProbabilityMeasure μ] (I : Type) [Fintype I] (w : Hist (Option (Fin T × S × A)) Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist (Option (Fin T × S × A)) Y → I → Fin T → Unit → S → A) (N : ℕ),
      ∫⁻ θ, D.loss μ N [] θ ∂μ ≤ ((1 + T * Fintype.card S * Fintype.card A) * (1 + T * Fintype.card S) : ℕ) *
        ∫⁻ θ, (mdp lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay).loss w s N [] θ ∂μ := by
  obtain ⟨D, hD⟩ := mdp_draw lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay hB hpay
  refine ⟨D, hD, fun μ _ I _ w hw s N => ?_⟩
  have h := target_ratio (μ := μ) (r := 1 + T * Fintype.card S) D (mdp_clock lik nxt _ (fun _ => ()) pay) (fun σ => ?_) hw s N
  · rwa [← Nat.cast_mul] at h
  · have hsub : span (mdp lik nxt (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay) σ ⊆ insert none (Finset.univ.image fun q : Fin T × S => some (q.1, q.2, σ q.1 () q.2)) := fun j hj => by
      obtain ⟨u, hu⟩ := (Finset.mem_filter.1 hj).2
      rcases mdp_visit nxt _ (fun _ => ()) σ u j hu with rfl | ⟨t, m, x, rfl⟩
      · exact Finset.mem_insert_self _ _
      · exact Finset.mem_insert_of_mem (Finset.mem_image.2 ⟨(t, x), Finset.mem_univ _, rfl⟩)
    refine (Finset.card_le_card hsub).trans ((Finset.card_insert_le _ _).trans ?_)
    have := (Finset.card_image_le (s := (Finset.univ : Finset (Fin T × S))) (f := fun q => (some (q.1, q.2, σ q.1 () q.2) : Option (Fin T × S × A))))
    simp only [Finset.card_univ, Fintype.card_prod, Fintype.card_fin] at this
    omega

end Mdp

end Target
end Bamdp

#print axioms Bamdp.Target.target_ratio
#print axioms Bamdp.Target.lookahead_ratio
#print axioms Bamdp.Target.exists_draw
#print axioms Bamdp.Target.tries_ratio
#print axioms Bamdp.Target.mdp_ratio
#print axioms Bamdp.Target.mdp_lookahead_ratio
#print axioms Bamdp.Target.markov_ratio
