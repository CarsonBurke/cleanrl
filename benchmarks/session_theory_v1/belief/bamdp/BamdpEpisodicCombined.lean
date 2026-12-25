import BamdpTarget
import Mathlib.Probability.Moments.Variance

/-!
# One agent with both guarantees, inside episodes

`BamdpTarget` draws a target and stays within a factor `(1 + T S A)²` of any other agent, for every prior. Optimistic rules have rates in the number of episodes, but pass over a probe that is known
to pay less, and a rule that never probes has no such factor (`BamdpLocal.no_probe_unbounded`). This file joins the two for episodic problems with countably many outcomes, the worlds of `BamdpTarget`.

**The agent** (`mixed`). It has a finite list of candidate rules. Before an episode it compares moves. A move is a plan for this episode, out of the plans some candidate may play now, and a candidate to
follow afterwards. It makes the move with the least expected loss over the episodes left, given what it has seen. It may do so before every episode or only before some, `checks`, and in between
plays on as the candidate it holds.

**Results.** The agent's prior is the one the loss is averaged over.
* `mixed_le`: it loses at most what each candidate loses, plus the errors `ε` of its choices, one for each check. The first episode must have a check. More checks are not needed.
* `optimist_rate`: a rate for optimism in these worlds. The rule acts on the best world that is still plausible: no world makes what was seen more than `1 + (episodes left)` times as likely. In each
  of finitely many worlds `Θ` it loses at most `rate = B |Θ| (log (1 + N) + (1 + log (1 + N) / 2) / γ)`, `B` the most an episode can lose. `γ` says how well one episode tells two worlds apart:
  a plan that pays more in `θ'` than in `θ` shows different things in the two, `1 - ∑ √(p q) ≥ γ` for the chances `p`, `q` of what it shows (`Tells`). With finitely many worlds and plans
  there is always such a `γ > 0` (`exists_tells`).
* `both`, `mdp_both`: so one agent, from the drawing rule and the optimistic rule, loses at most `(1 + T S A)²` times what any agent loses, for every prior over the worlds, and at most `rate`, there with
  `B = 1 + T` times the most a visit pays.
* `Lamp.lamp_both`: a problem where every hypothesis holds, `γ = 1/50` included (`Lamp.tells`): at most `81` times what any agent loses, and at most `300 + 156 log (1 + N)`.
* `relay_le`: the induction behind `mixed_le` for any memory, also with infinitely many outcomes. The memory must hold the episodes left and all that a candidate has frozen, and the functions must be
  measurable for `run` to be an expected loss.

**What it costs to compute.** With `k` candidates that draw from lists of `m` plans there are `k² m` moves; in `mdp_both` `4 (1 + T S A)`, of which at most `2 (2 + T S A)` differ.
* Exact expectations run over all beliefs that can be reached. With finitely many outcomes a belief is a count of outcomes for each target, and their number is at most a power of `N` with an exponent of order `T S A`
  times the outcomes.
* By simulation (`sample_least`, `sampled_fits`, `sampled_le`): draw a world from the belief, live out the episodes left with the move and its candidate, add up `cost`, the pay of the best plan for the
  drawn world less that of the plan taken, both expected and not as they fall out. With `M` such lives for each move a check costs at most `2 V √(moves / M)` in loss, `V` the standard deviation of a simulated
  loss, at most half its range. An error of `δ` takes `M = 4 V² moves / δ²`, that is `4 V² moves² / δ²` simulated lives, each of up to `N` episodes of `T` steps. `V` can grow like `N`.
  That a simulated life has the right mean is a hypothesis (`hmean`). The simulator is not built here.
* The errors are added, also to the factor: that guarantee is kept only if `δ` is small against the Bayes loss.
* One check, before the first episode, is enough for both guarantees, and can be made before the life begins. That is little more than running whichever rule has the lower predicted loss. More
  checks keep the guarantees if they are exact, and each adds its error if not.
* The candidates have to be run in the simulation. The optimistic rule needs one backward induction per world, once, and per episode an update of `|Θ|` likelihoods. The drawing rule needs, per
  episode and target, the plan with the least expected loss per chance of a visit: by enumeration `A^(T S)` plans that act by step and state (`A^(T |M| S)` with an episode memory) times `|Θ|` worlds.
  In general this is hard: for the first state it is the best plan for a weighted set of models, known to be NP-hard. That is the bottleneck, not the comparison.

**Measured** (exact dynamic programmes for the lamp problem, prior 1/2, the good door paying with chance `1/2 + d`, the lamp right with chance 19/20, `N` = 10, 100, 1000). Loss over Bayes loss
for `d = 0.05, 0.1, 0.2`: drawing rule 1.29 to 1.84; optimistic rule 1.17 to 15.9, growing, when ties between worlds go to a fixed one, as here, and 1.00 to 4.4 when they go to the likelier one; the joint agent with a check before every episode 1.00 to 1.14, with one check 1.02 to 1.29. Choosing by
simulation before every episode, `M` lives for each of the 6 different moves: at `N = 1000` and `d = 0.05` 4.5 with `M = 100`, 1.8 with `M = 1000`, 1.14 with `M = 10⁴` (errors of the means taken as normal). So with few simulated
lives this is worse than the drawing rule alone, 1.82 there, and than one exact check, 1.29. Moving only between the two rules, with the plans they draw themselves, still loses up to 1.8 times the Bayes loss: the gain is in comparing plans.

**What it does not say.**
* The optimistic rule here is not the Gaussian one of `BamdpEpisodicLai`. `BamdpTarget` needs countably many outcomes and that file has Gaussian ones. Its rate (`log³ N` for one output, `(log N)^(3 + m/2)`
  for `m`, for a Gaussian prior under which small gaps are rare) and the factor are not joined. `relay_le` would join them, given the factor for Gaussian outcomes and both bounds as expectations under
  the memory. Neither is proved.
* `rate` needs finitely many worlds, the true one among them. `|Θ|` enters as a factor and `γ` can be tiny. In the lamp problem the bound is below `N / 5`, what always taking the wrong door loses, only from
  about `N = 8600`. Like the factor it holds for every prior over the worlds.
* The optimistic rule alone has the rate in each world, the joint agent only in the mean over the prior.
* Up to its factor the drawing rule has every such rate already, in the mean over the prior, since it loses at most `(1 + T S A)²` times what the optimistic rule loses. What the joint agent adds is the rate
  without that factor.
* Checks are at the start of episodes. All else as in `BamdpTarget`: plans are chosen before the episode, the memory within an episode is finite, `N` is known.

**Borrowed.** Choosing by simulating one or several rules to the end: rollout (Bertsekas; Chang, Givan and Chong 2004, "parallel rollout"). For one-step problems: `BamdpCombined`, `BamdpShare`.
Logarithmic rates over a finite set of parameters: Agrawal, Teneketzis and Anantharam 1989, for controlled Markov chains. Optimism over a finite set of models: Lattimore, Hutter and Sunehag 2013.
Plausible sets from likelihood ratios: Liu, Chung, Szepesvári and Jin 2022. The root of the likelihood ratio as a potential: Hellinger affinity, Le Cam. The best plan for a weighted set of models: Steimle,
Kaufman and Denton 2021. No claim of novelty is made for any part.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Target
namespace Switch

/-! ### 1. A plan now, a candidate afterwards -/

section Follow

variable {Θ J Y Pl I K L : Type*}
variable [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I] [Fintype K] [Fintype L]
variable (G : World Θ J Y Pl) (μ : Measure Θ) (w : K → Hist J Y → I → ℝ≥0∞) (s : K → Hist J Y → I → Pl)

/-- Loss in world `θ`, over `n` more episodes, of an agent that holds one candidate at a time. Before each episode it makes a move `l` with chance `q n H c l`, where `c` is the
candidate it holds, `n` the episodes left and `H` what it has seen: it plays plan `plan H l` in this episode and holds candidate `next l` from then on. -/
noncomputable def follow (q : ℕ → Hist J Y → K → L → ℝ≥0∞) (plan : Hist J Y → L → Pl) (next : L → K) : ℕ → K → Hist J Y → Θ → ℝ≥0∞
  | 0, _, _, _ => 0
  | n + 1, c, H, θ => ∑ l, q (n + 1) H c l * ∫⁻ u, (G.cost (plan H l) θ + follow q plan next n (next l) (H ++ [(G.tree (plan H l)).seen u]) θ) ∂G.draw θ

/-- Loss in world `θ` of plan `σ` now and candidate `c` in the `n` episodes after it. -/
noncomputable def pair (c : K) (n : ℕ) (H : Hist J Y) (σ : Pl) (θ : Θ) : ℝ≥0∞ :=
  G.cost σ θ + ∫⁻ u, G.loss (w c) (s c) n (H ++ [(G.tree σ).seen u]) θ ∂G.draw θ

/-- Its expectation given what was seen. -/
noncomputable def bet (c : K) (n : ℕ) (H : Hist J Y) (σ : Pl) : ℝ≥0∞ := ∫⁻ θ, pair G w s c n H σ θ ∂G.belief μ H

/-- Expected loss of candidate `c` over `n` more episodes, given what was seen. -/
noncomputable def worth (c : K) (n : ℕ) (H : Hist J Y) : ℝ≥0∞ := ∫⁻ θ, G.loss (w c) (s c) n H θ ∂G.belief μ H

variable {G μ w s} {q : ℕ → Hist J Y → K → L → ℝ≥0∞} {plan : Hist J Y → L → Pl} {next : L → K}

lemma follow_meas : ∀ n c H, Measurable (follow G q plan next n c H)
  | 0, _, _ => measurable_const
  | n + 1, _, _ => Finset.measurable_sum _ fun _ _ => measurable_const.mul (meas_draw fun _ => (G.cost_meas _).add (follow_meas n _ _))

lemma pair_meas (c : K) (n : ℕ) (H : Hist J Y) (σ : Pl) : Measurable (pair G w s c n H σ) := (G.cost_meas _).add (meas_draw fun _ => meas_loss n _)

lemma loss_pair (c : K) (n : ℕ) (H : Hist J Y) (θ : Θ) : G.loss (w c) (s c) (n + 1) H θ = ∑ i, w c H i * pair G w s c n H (s c H i) θ := by
  simp only [World.loss, World.total, pair]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [lintegral_add_left Measurable.of_discrete, lintegral_const, measure_univ, mul_one]

/-- A candidate is worth the average of its own plans followed by itself. -/
lemma worth_bet (c : K) (n : ℕ) (H : Hist J Y) : worth G μ w s c (n + 1) H = ∑ i, w c H i * bet G μ w s c n H (s c H i) := by
  simp only [worth, bet, loss_pair]
  rw [lintegral_finsetSum _ fun i _ => (pair_meas c n H _).const_mul _]
  exact Finset.sum_congr rfl fun i _ => lintegral_const_mul _ (pair_meas c n H _)

variable [IsProbabilityMeasure μ]

/-- One episode, if each candidate held from the next one on costs at most `e` more than the candidate itself. -/
lemma follow_step (hq : ∀ n H c, ∑ l, q n H c l = 1) {n : ℕ} {e : ℝ≥0∞} {H : Hist J Y}
    (ih : ∀ c' (o : J → Option Y), ∫⁻ θ, G.like (H ++ [o]) θ * follow G q plan next n c' (H ++ [o]) θ ∂μ ≤ ∫⁻ θ, G.like (H ++ [o]) θ * (G.loss (w c') (s c') n (H ++ [o]) θ + e) ∂μ) (c : K) :
    ∫⁻ θ, G.like H θ * follow G q plan next (n + 1) c H θ ∂μ ≤ ∫⁻ θ, G.like H θ * (∑ l, q (n + 1) H c l * pair G w s (next l) n H (plan H l) θ + e) ∂μ := by
  have m0 : ∀ l, Measurable fun θ => pair G w s (next l) n H (plan H l) θ + e := fun l => (pair_meas _ _ _ _).add measurable_const
  have m1 : ∀ l, Measurable fun θ => ∫⁻ u, (G.cost (plan H l) θ + follow G q plan next n (next l) (H ++ [(G.tree (plan H l)).seen u]) θ) ∂G.draw θ :=
    fun l => meas_draw fun u => (G.cost_meas _).add (follow_meas n _ _)
  have key : ∀ l, ∫⁻ θ, G.like H θ * ∫⁻ u, (G.cost (plan H l) θ + follow G q plan next n (next l) (H ++ [(G.tree (plan H l)).seen u]) θ) ∂G.draw θ ∂μ ≤
      ∫⁻ θ, G.like H θ * (pair G w s (next l) n H (plan H l) θ + e) ∂μ := fun l => by
    have e1 : ∀ θ, pair G w s (next l) n H (plan H l) θ + e =
        ∫⁻ u, (G.cost (plan H l) θ + (G.loss (w (next l)) (s (next l)) n (H ++ [(G.tree (plan H l)).seen u]) θ + e)) ∂G.draw θ := fun θ => by
      simp only [pair, ← add_assoc]
      rw [lintegral_add_right _ measurable_const, lintegral_add_left Measurable.of_discrete, lintegral_const, lintegral_const, measure_univ, mul_one, mul_one]
    simp only [e1]
    refine split_le H _ (g := fun u θ => G.cost (plan H l) θ + follow G q plan next n (next l) (H ++ [(G.tree (plan H l)).seen u]) θ)
      (g' := fun u θ => G.cost (plan H l) θ + (G.loss (w (next l)) (s (next l)) n (H ++ [(G.tree (plan H l)).seen u]) θ + e))
      (fun u u' hu => congrArg (fun o θ => G.cost (plan H l) θ + follow G q plan next n (next l) (H ++ [o]) θ) hu)
      (fun u u' hu => congrArg (fun o θ => G.cost (plan H l) θ + (G.loss (w (next l)) (s (next l)) n (H ++ [o]) θ + e)) hu) (fun u => (G.cost_meas _).add (follow_meas n _ _))
      (fun u => (G.cost_meas _).add ((meas_loss n _).add measurable_const)) fun u => ?_
    simp only [mul_add (G.like _ _) (G.cost _ _)]
    rw [lintegral_add_left (like_mul _ (G.cost_meas _)), lintegral_add_left (like_mul _ (G.cost_meas _))]
    exact add_le_add le_rfl (ih (next l) _)
  have e2 : ∀ θ, G.like H θ * (∑ l, q (n + 1) H c l * pair G w s (next l) n H (plan H l) θ + e) = ∑ l, q (n + 1) H c l * (G.like H θ * (pair G w s (next l) n H (plan H l) θ + e)) := fun θ => by
    simp only [mul_left_comm (q (n + 1) H c _), ← Finset.mul_sum]
    simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hq, one_mul]
  simp only [e2, follow, Finset.mul_sum, mul_left_comm (G.like H _)]
  rw [lintegral_finsetSum _ fun l _ => (like_mul H (m1 l)).const_mul _, lintegral_finsetSum _ fun l _ => (like_mul H (m0 l)).const_mul _]
  refine Finset.sum_le_sum fun l _ => ?_
  rw [lintegral_const_mul _ (like_mul H (m1 l)), lintegral_const_mul _ (like_mul H (m0 l))]
  exact mul_le_mul_right (key l) _

/-- **The agent loses no more than any candidate, up to the errors of its choices.** `hs`: before each episode, given what was seen, the moves it may make are expected to lose at most
`ε n` more than the candidate it holds. `h0`: before the first episode this is so against every candidate. -/
theorem follow_le (hq : ∀ n H c, ∑ l, q n H c l = 1) {N : ℕ} {ε : ℕ → ℝ≥0∞} {c0 : K}
    (hs : ∀ n H c, H.length + (n + 1) = N → H ≠ [] → IsProbabilityMeasure (G.belief μ H) → ∑ l, q (n + 1) H c l * bet G μ w s (next l) n H (plan H l) ≤ worth G μ w s c (n + 1) H + ε (n + 1))
    (h0 : ∀ n c, n + 1 = N → ∑ l, q N [] c0 l * bet G μ w s (next l) n [] (plan [] l) ≤ worth G μ w s c N [] + ε N) (c : K) :
    ∫⁻ θ, follow G q plan next N c0 [] θ ∂μ ≤ ∫⁻ θ, G.loss (w c) (s c) N [] θ ∂μ + ∑ n ∈ Finset.range N, ε (n + 1) := by
  have up : ∀ n H c, ∑ l, q (n + 1) H c l * bet G μ w s (next l) n H (plan H l) = ∫⁻ θ, ∑ l, q (n + 1) H c l * pair G w s (next l) n H (plan H l) θ ∂G.belief μ H := fun n H c => by
    rw [lintegral_finsetSum _ fun l _ => (pair_meas _ _ _ _).const_mul _]
    exact Finset.sum_congr rfl fun l _ => (lintegral_const_mul _ (pair_meas _ _ _ _)).symm
  have go : ∀ n H, H.length + n = N → H ≠ [] → ∀ c, ∫⁻ θ, G.like H θ * follow G q plan next n c H θ ∂μ ≤
      ∫⁻ θ, G.like H θ * (G.loss (w c) (s c) n H θ + ∑ j ∈ Finset.range n, ε (j + 1)) ∂μ := by
    intro n
    induction n with
    | zero => intro H _ _ c; simp [follow]
    | succ n ih =>
      intro H hH hne c
      refine (follow_step (w := w) (s := s) hq (fun c' o => ih _ (by simp; omega) (by simp) c') c).trans ?_
      refine of_belief H ((Finset.measurable_sum _ fun l _ => (pair_meas _ _ _ _).const_mul _).add measurable_const) ((meas_loss _ _).add measurable_const) fun hP => ?_
      have := hs n H c hH hne hP
      rw [up] at this
      rw [lintegral_add_right _ measurable_const, lintegral_add_right _ measurable_const, lintegral_const, lintegral_const, measure_univ, mul_one, mul_one, Finset.sum_range_succ,
        add_comm (∑ j ∈ _, _), ← add_assoc]
      exact add_le_add this le_rfl
  have hb : G.belief μ [] = μ := by
    have h1 : G.like [] = fun _ => 1 := by ext; simp [World.like]
    simp [World.belief, h1]
  cases N with
  | zero => simp [follow]
  | succ n =>
    have := follow_step (G := G) (μ := μ) (H := []) (w := w) (s := s) hq (fun c' o => go n _ (by simp; omega) (by simp) c') c0
    simp only [World.like, List.map_nil, List.prod_nil, one_mul] at this
    refine this.trans ?_
    have h1 := h0 n c rfl
    rw [up, worth, hb] at h1
    rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one, Finset.sum_range_succ, add_comm (∑ j ∈ _, _), ← add_assoc]
    exact add_le_add h1 le_rfl

/-- An agent without draws, seen as one that draws from a list all of whose entries are the same. -/
lemma loss_const {p : Hist J Y → I → ℝ≥0∞} (hp : ∀ H, ∑ i, p H i = 1) (h : Hist J Y → Pl) : ∀ n H θ, G.loss p (fun H _ => h H) n H θ = plain G h n H θ
  | 0, _, _ => rfl
  | n + 1, H, θ => by
    have ih : ∀ H', G.total (fun σ θ _ => G.cost σ θ) p (fun H _ => h H) n H' θ = G.total (fun σ θ _ => G.cost σ θ) (fun _ (_ : Unit) => 1) (fun H _ => h H) n H' θ := fun H' => loss_const hp h n H' θ
    simp only [plain, World.loss, World.total, ih]
    rw [← Finset.sum_mul, hp]; simp

/-! ### 2. The agent -/

/-- A move: a candidate to hold afterwards, and a plan for now, drawn from the plans that some candidate may play at this point. -/
abbrev Move (K I : Type*) := K × K × I

/-- The plan of a move. -/
def now (s : K → Hist J Y → I → Pl) (H : Hist J Y) (l : Move K I) : Pl := s l.2.1 H l.2.2

/-- Before an episode in `checks`, counted by the episodes left, draw a move with chances `r`. Otherwise play on as the candidate held would. -/
noncomputable def moves (w : K → Hist J Y → I → ℝ≥0∞) (checks : Finset ℕ) (r : ℕ → Hist J Y → Move K I → ℝ≥0∞) (n : ℕ) (H : Hist J Y) (c : K) (l : Move K I) : ℝ≥0∞ :=
  if n ∈ checks then r n H l else if l.1 = c ∧ l.2.1 = c then w c H l.2.2 else 0

variable (G w s) in
/-- Loss of this agent. `c0` matters only if the first episode is not in `checks`. -/
noncomputable def mixed (checks : Finset ℕ) (r : ℕ → Hist J Y → Move K I → ℝ≥0∞) (c0 : K) (N : ℕ) (θ : Θ) : ℝ≥0∞ :=
  follow G (moves w checks r) (now s) Prod.fst N c0 [] θ

lemma stay_sum (f : K → K → I → ℝ≥0∞) (c : K) : ∑ l : Move K I, (if l.1 = c ∧ l.2.1 = c then f l.1 l.2.1 l.2.2 else 0) = ∑ i, f c c i := by
  rw [Fintype.sum_prod_type, Finset.sum_eq_single c, Fintype.sum_prod_type, Finset.sum_eq_single c]
  · simp
  · intro b _ hb; simp [hb]
  · simp
  · intro b _ hb; simp [hb]
  · simp

/-- **Best of all candidates.** At each check the moves drawn are expected to lose at most `ε n` more than any other move, given what was seen. The first episode has a check. Then the
agent loses at most the errors of its checks more than every candidate. -/
theorem mixed_le (hw : ∀ c H, ∑ i, w c H i = 1) {checks : Finset ℕ} {r : ℕ → Hist J Y → Move K I → ℝ≥0∞} (hr : ∀ n H, ∑ l, r n H l = 1) {ε : ℕ → ℝ≥0∞} {N : ℕ} (hN : N ∈ checks)
    (h : ∀ n H, n + 1 ∈ checks → H.length + (n + 1) = N → IsProbabilityMeasure (G.belief μ H) → ∀ l', ∑ l, r (n + 1) H l * bet G μ w s l.1 n H (now s H l) ≤
      bet G μ w s l'.1 n H (now s H l') + ε (n + 1)) (c0 c : K) :
    ∫⁻ θ, mixed G w s checks r c0 N θ ∂μ ≤ ∫⁻ θ, G.loss (w c) (s c) N [] θ ∂μ + ∑ n ∈ (Finset.range N).filter (· + 1 ∈ checks), ε (n + 1) := by
  have at_check : ∀ n H, n + 1 ∈ checks → H.length + (n + 1) = N → IsProbabilityMeasure (G.belief μ H) → ∀ c c', ∑ l, moves w checks r (n + 1) H c l * bet G μ w s l.1 n H (now s H l) ≤
      worth G μ w s c' (n + 1) H + ε (n + 1) := fun n H hn hH hP c c' => by
    simp only [moves, ite_eq_left hn]
    calc _ = ∑ i, w c' H i * ∑ l, r (n + 1) H l * bet G μ w s l.1 n H (now s H l) := by rw [← Finset.sum_mul, hw, one_mul]
      _ ≤ ∑ i, w c' H i * (bet G μ w s c' n H (s c' H i) + ε (n + 1)) := Finset.sum_le_sum fun i _ => mul_le_mul_right (h n H hn hH hP (c', c', i)) _
      _ = _ := by simp only [mul_add, Finset.sum_add_distrib]; rw [← Finset.sum_mul, hw, one_mul, worth_bet]
  have hb : IsProbabilityMeasure (G.belief μ []) := by
    have h1 : G.like [] = fun _ => 1 := by ext; simp [World.like]
    have : G.belief μ [] = μ := by simp [World.belief, h1]
    rw [this]; infer_instance
  have := follow_le (G := G) (μ := μ) (w := w) (s := s) (q := moves w checks r) (plan := now s) (next := Prod.fst) (N := N) (ε := fun n => if n ∈ checks then ε n else 0) (c0 := c0)
    (fun n H c => by
      by_cases hn : n ∈ checks
      · simp only [moves, ite_eq_left hn]; exact hr n H
      · simp only [moves, ite_eq_right hn]; rw [stay_sum (fun _ _ i => w c H i)]; exact hw c H)
    (fun n H c hH _ hP => by
      by_cases hn : n + 1 ∈ checks
      · rw [ite_eq_left hn]; exact at_check n H hn hH hP c c
      · simp only [moves, ite_eq_right hn, ite_mul, zero_mul, add_zero]
        exact (stay_sum (fun c1 c2 i => w c H i * bet G μ w s c1 n H (s c2 H i)) c).trans_le (worth_bet c n H).ge)
    (fun n c hn => by subst hn; rw [ite_eq_left hN]; exact at_check n [] hN (by simp) hb c0 c) c
  refine this.trans (add_le_add le_rfl (le_of_eq ?_))
  rw [Finset.sum_filter]

/-- With exact expectations there is such an agent without errors: take a move with the least expected loss. -/
lemma exists_exact [Nonempty K] [Nonempty I] : ∃ r : ℕ → Hist J Y → Move K I → ℝ≥0∞, (∀ n H, ∑ l, r n H l = 1) ∧
    ∀ n H l', ∑ l, r (n + 1) H l * bet G μ w s l.1 n H (now s H l) ≤ bet G μ w s l'.1 n H (now s H l') := by
  choose f hf using fun (n : ℕ) (H : Hist J Y) => Finite.exists_min fun l : Move K I => bet G μ w s l.1 n H (now s H l)
  exact ⟨fun n H l => if l = f (n - 1) H then 1 else 0, fun n H => by simp, fun n H l' => by simpa using hf n H l'⟩

end Follow

/-- **The induction for any memory**, one with infinitely many values included, as in a Gaussian model. `X` holds the memory at the start of an episode, the episodes left and whatever a candidate has frozen. Move `l` loses `now l x` in the mean in the episode
and leads to the next memory by `κ l`. `W c n x` is any promise for candidate `c`, for example what it is expected to lose over `n` more episodes. If the moves made before each episode keep the promise
of the candidate held up to `ε n`, the agent keeps it up to `∑ ε`. -/
theorem relay_le {X K L : Type*} [MeasurableSpace X] [Fintype L] (now : L → X → ℝ≥0∞) (κ : L → Kernel X X) [∀ l, IsMarkovKernel (κ l)] (next : L → K) (q : ℕ → X → K → L → ℝ≥0∞)
    (hq : ∀ n x c, ∑ l, q n x c l = 1) (W : K → ℕ → X → ℝ≥0∞) (ε : ℕ → ℝ≥0∞)
    (hW : ∀ n x c, ∑ l, q (n + 1) x c l * (now l x + ∫⁻ x', W (next l) n x' ∂κ l x) ≤ W c (n + 1) x + ε (n + 1)) (run : K → ℕ → X → ℝ≥0∞) (run0 : ∀ c x, run c 0 x = 0)
    (runS : ∀ c n x, run c (n + 1) x = ∑ l, q (n + 1) x c l * (now l x + ∫⁻ x', run (next l) n x' ∂κ l x)) :
    ∀ n c x, run c n x ≤ W c n x + ∑ j ∈ Finset.range n, ε (j + 1)
  | 0, c, x => by rw [run0]; exact zero_le
  | n + 1, c, x => by
    rw [runS, Finset.sum_range_succ]
    set e := ∑ j ∈ Finset.range n, ε (j + 1)
    calc _ ≤ ∑ l, q (n + 1) x c l * (now l x + ∫⁻ x', W (next l) n x' ∂κ l x + e) := Finset.sum_le_sum fun l _ => mul_le_mul_right (by
          rw [add_assoc]
          refine add_le_add le_rfl ((lintegral_mono fun x' => relay_le now κ next q hq W ε hW run run0 runS n (next l) x').trans ?_)
          rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]) _
      _ = ∑ l, q (n + 1) x c l * (now l x + ∫⁻ x', W (next l) n x' ∂κ l x) + e := by simp only [mul_add _ _ e, Finset.sum_add_distrib]; rw [← Finset.sum_mul, hq, one_mul]
      _ ≤ W c (n + 1) x + ε (n + 1) + e := add_le_add (hW n x c) le_rfl
      _ = _ := by ring

/-! ### 3. Choosing by samples -/

section Sample

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- **The price of sampling.** Each candidate `c` has `M` independent samples with mean `L c` and standard deviation at most `V`. The candidate with the least sample mean is
in the mean at most `2 V √(|K| / M)` worse than any candidate. Samples between `0` and `R` have `V ≤ R / 2`. -/
theorem sample_least [MeasurableSpace K] [MeasurableSingletonClass K] {M : ℕ} (hM : 0 < M) {V : ℝ} (hV : 0 ≤ V) (ν : K → Measure ℝ) [∀ c, IsProbabilityMeasure (ν c)]
    (hν : ∀ c, ∀ᵐ x ∂ν c, 0 ≤ x) (hν2 : ∀ c, MemLp (fun x : ℝ => x) 2 (ν c)) (hνV : ∀ c, Var[fun x : ℝ => x; ν c] ≤ V ^ 2) {pick : (K × Fin M → ℝ) → K} (mp : Measurable pick)
    (hp : ∀ (x : K × Fin M → ℝ) c, ∑ i, x (pick x, i) ≤ ∑ i, x (c, i)) (c : K) :
    ∑ c', Measure.pi (fun p : K × Fin M => ν p.1) (pick ⁻¹' {c'}) * ENNReal.ofReal (∫ x, x ∂ν c') ≤ ENNReal.ofReal (∫ x, x ∂ν c + 2 * V * √(Fintype.card K / M)) := by
  set P := Measure.pi fun p : K × Fin M => ν p.1 with hP
  set L : K → ℝ := fun c => ∫ x, x ∂ν c with hL
  have M0 : (0 : ℝ) < M := by exact_mod_cast hM
  have L0 : ∀ c, 0 ≤ L c := fun c => integral_nonneg_of_ae (hν c)
  have mem : ∀ p : K × Fin M, MemLp (fun x : K × Fin M → ℝ => x p) 2 P := fun p =>
    (hν2 p.1).comp_measurePreserving (measurePreserving_eval (fun p : K × Fin M => ν p.1) p)
  -- error of one sample mean
  let D : K → (K × Fin M → ℝ) → ℝ := fun c x => (∑ i, x (c, i)) / M - L c
  have sq : ∀ c, Integrable (fun x => D c x ^ 2) P ∧ ∫ x, D c x ^ 2 ∂P ≤ V ^ 2 / M := fun c => by
    have mS : MemLp (∑ i : Fin M, fun x : K × Fin M → ℝ => x (c, i)) 2 P := memLp_finsetSum' _ fun i _ => mem (c, i)
    have mean : ∫ x, (∑ i : Fin M, fun x : K × Fin M → ℝ => x (c, i)) x ∂P = M * L c := by
      simp only [Finset.sum_apply]
      rw [integral_finsetSum _ fun i _ => (mem (c, i)).integrable one_le_two]
      have : ∀ i : Fin M, ∫ x, x (c, i) ∂P = L c := fun i =>
        integral_comp_eval (μ := fun p : K × Fin M => ν p.1) (i := (c, i)) (f := fun x => x) aestronglyMeasurable_id
      simp [this]
    have var : Var[∑ i : Fin M, fun x : K × Fin M → ℝ => x (c, i); P] ≤ M * V ^ 2 := by
      have ind : iIndepFun (fun (p : K × Fin M) (x : K × Fin M → ℝ) => x p) P := iIndepFun_pi (X := fun _ x => x) fun _ => aemeasurable_id
      rw [IndepFun.variance_sum (fun i _ => mem (c, i)) fun i _ j _ hij => ind.indepFun (by simpa using hij)]
      refine (Finset.sum_le_sum (g := fun _ => V ^ 2) fun i _ => ?_).trans (by simp)
      have h := (measurePreserving_eval (fun p : K × Fin M => ν p.1) (c, i)).variance_fun_comp (f := fun x : ℝ => x) aemeasurable_id
      exact h.trans_le (hνV c)
    have e : ∀ x, D c x ^ 2 = (M : ℝ)⁻¹ ^ 2 * ((∑ i : Fin M, fun x : K × Fin M → ℝ => x (c, i)) x - ∫ x, (∑ i : Fin M, fun x : K × Fin M → ℝ => x (c, i)) x ∂P) ^ 2 := fun x => by
      rw [mean]; simp only [D, Finset.sum_apply]; field_simp
    refine ⟨?_, ?_⟩
    · simp only [e]; exact ((mS.sub (memLp_const _)).integrable_sq).const_mul _
    · simp only [e]
      rw [integral_const_mul, ← variance_eq_integral mS.aestronglyMeasurable.aemeasurable]
      calc _ ≤ (M : ℝ)⁻¹ ^ 2 * (M * V ^ 2) := by gcongr
        _ = _ := by field_simp
  -- all errors together
  let T : (K × Fin M → ℝ) → ℝ := fun x => ∑ c, D c x ^ 2
  have T0 : ∀ x, 0 ≤ T x := fun x => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have iT : Integrable T P := integrable_finsetSum _ fun c _ => (sq c).1
  have mT : ∫ x, T x ∂P ≤ Fintype.card K * (V ^ 2 / M) := by
    rw [integral_finsetSum _ fun c _ => (sq c).1]
    exact (Finset.sum_le_sum fun c _ => (sq c).2).trans (by simp)
  have big : ∀ x c, |D c x| ≤ √(T x) := fun x c => Real.abs_le_sqrt (Finset.single_le_sum (f := fun c => D c x ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ c))
  set K0 : ℝ := 2 * V * √(Fintype.card K / M) with hK0
  have K00 : 0 ≤ K0 := by positivity
  have mean : ∫ x, 2 * √(T x) ∂P ≤ K0 ∧ Integrable (fun x => 2 * √(T x)) P := by
    have is : Integrable (fun x => √(T x)) P := by
      refine (iT.add (integrable_const 1)).mono' (Real.continuous_sqrt.comp_aestronglyMeasurable iT.aestronglyMeasurable) (Filter.Eventually.of_forall fun x => ?_)
      rw [Real.norm_of_nonneg (Real.sqrt_nonneg _)]
      have := Real.sq_sqrt (T0 x); simp only [Pi.add_apply]; nlinarith [sq_nonneg (√(T x) - 1)]
    refine ⟨?_, is.const_mul _⟩
    rw [integral_const_mul]
    have i2 : Integrable (fun x => √(T x) ^ 2) P := by simpa only [Real.sq_sqrt (T0 _)] using iT
    have cs : (∫ x, √(T x) ∂P) ^ 2 ≤ ∫ x, T x ∂P := by
      have h := variance_nonneg (fun x => √(T x)) P
      rw [variance_eq_sub ((memLp_two_iff_integrable_sq is.aestronglyMeasurable).2 i2)] at h
      simp only [Pi.pow_apply, Real.sq_sqrt (T0 _)] at h
      linarith
    refine abs_le_of_sq_le_sq' (a := 2 * ∫ x, √(T x) ∂P) ?_ K00 |>.2
    rw [hK0, mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
    calc _ ≤ 2 ^ 2 * (Fintype.card K * (V ^ 2 / M)) := by gcongr; exact cs.trans mT
      _ = _ := by field_simp
  have pt : ∀ x, L (pick x) ≤ L c + 2 * √(T x) := fun x => by
    have h1 := (abs_le.1 (big x (pick x))).1
    have h2 := (abs_le.1 (big x c)).2
    have h3 : (∑ i, x (pick x, i)) / M ≤ (∑ i, x (c, i)) / M := by have := hp x c; gcongr
    simp only [D] at h1 h2; linarith
  calc ∑ c', P (pick ⁻¹' {c'}) * ENNReal.ofReal (L c') = ∫⁻ x, ENNReal.ofReal (L (pick x)) ∂P := by
        have : ∀ x, ENNReal.ofReal (L (pick x)) = ∑ c', (pick ⁻¹' {c'}).indicator (fun _ => ENNReal.ofReal (L c')) x := fun x => by
          simp [Set.indicator]
        simp only [this]
        rw [lintegral_finsetSum _ fun c' _ => measurable_const.indicator (mp (measurableSet_singleton c'))]
        exact Finset.sum_congr rfl fun c' _ => by rw [lintegral_indicator_const (mp (measurableSet_singleton c')), mul_comm]
    _ ≤ ∫⁻ x, ENNReal.ofReal (L c + 2 * √(T x)) ∂P := lintegral_mono fun x => ENNReal.ofReal_le_ofReal (pt x)
    _ = ENNReal.ofReal (∫ x, (L c + 2 * √(T x)) ∂P) := (ofReal_integral_eq_lintegral_ofReal ((integrable_const _).add mean.2)
        (Filter.Eventually.of_forall fun x => add_nonneg (L0 c) (by positivity))).symm
    _ ≤ _ := by
        refine ENNReal.ofReal_le_ofReal ?_
        rw [integral_add (integrable_const _) mean.2, integral_const, probReal_univ, one_smul]
        exact add_le_add le_rfl mean.1

/-- A choice of a least entry that is measurable. -/
lemma exists_pick [Nonempty K] [MeasurableSpace K] (M : ℕ) : ∃ pick : (K × Fin M → ℝ) → K, Measurable pick ∧ ∀ (x : K × Fin M → ℝ) c, ∑ i, x (pick x, i) ≤ ∑ i, x (c, i) := by
  let e := Fintype.equivFin K
  let P : (K × Fin M → ℝ) → Fin (Fintype.card K) → Prop := fun x a => ∀ c, ∑ i, x (e.symm a, i) ≤ ∑ i, x (c, i)
  have ex : ∀ x, ∃ a, P x a := fun x => by
    obtain ⟨c, hc⟩ := Finite.exists_min fun c => ∑ i, x (c, i)
    exact ⟨e c, fun c' => by simpa [P] using hc c'⟩
  choose f hf hmin using fun x => WellFounded.has_min (wellFounded_lt (α := Fin (Fintype.card K))) {a | P x a} (ex x)
  have mS : ∀ a, MeasurableSet {x | P x a} := fun a => by
    simp only [P, Set.ofPred_forall]
    exact MeasurableSet.iInter fun c => measurableSet_le (Finset.measurable_sum _ fun i _ => measurable_pi_apply _) (Finset.measurable_sum _ fun i _ => measurable_pi_apply _)
  have mf : Measurable f := measurable_to_countable' fun a => by
    have : f ⁻¹' {a} = {x | P x a} ∩ ⋂ b : {b // b < a}, {x | P x b}ᶜ := by
      ext x
      simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_inter_iff, Set.mem_ofPred_eq, Set.mem_iInter, Set.mem_compl_iff, Subtype.forall]
      constructor
      · rintro rfl; exact ⟨hf x, fun b hb hP => hmin x b hP hb⟩
      · rintro ⟨h1, h2⟩
        rcases lt_trichotomy (f x) a with h | h | h
        · exact absurd (hf x) (h2 _ h)
        · exact h
        · exact absurd h (hmin x a h1)
    rw [this]; exact (mS a).inter (MeasurableSet.iInter fun b => (mS _).compl)
  exact ⟨fun x => e.symm (f x), (measurable_of_countable e.symm).comp mf, fun x c => hf x c⟩

end Sample

section Sampled
variable {Θ J Y Pl I K : Type*}
variable [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I] [Fintype K]
variable {G : World Θ J Y Pl} {μ : Measure Θ} [IsProbabilityMeasure μ] {w : K → Hist J Y → I → ℝ≥0∞} {s : K → Hist J Y → I → Pl}
attribute [local instance] Classical.decEq

/-- The chance of each move, if before an episode with `n` left every move is tried in `M n` simulated lives and the one with the least mean loss is made. `ν n H l`: the law of the loss of one
simulated life that starts with move `l` after history `H`. -/
noncomputable def sampled (ν : ℕ → Hist J Y → Move K I → Measure ℝ) (M : ℕ → ℕ) (pick : (n : ℕ) → (Move K I × Fin (M n) → ℝ) → Move K I) (n : ℕ) (H : Hist J Y) (l : Move K I) : ℝ≥0∞ :=
  Measure.pi (fun p : Move K I × Fin (M n) => ν n H p.1) (pick n ⁻¹' {l})

/-- **What simulation costs.** A simulated life has the right mean and a standard deviation of at most `V n`. Then the choice meets the condition of `mixed_le` with the error
`2 V n √(moves / M n)`. -/
theorem sampled_fits {ν : ℕ → Hist J Y → Move K I → Measure ℝ} [∀ n H l, IsProbabilityMeasure (ν n H l)] {M : ℕ → ℕ} (hM : ∀ n, 0 < M n) {V : ℕ → ℝ}
    (hV : ∀ n, 0 ≤ V n) (h0 : ∀ n H l, ∀ᵐ x ∂ν n H l, 0 ≤ x) (h2 : ∀ n H l, MemLp (fun x : ℝ => x) 2 (ν n H l)) (hvar : ∀ n H l, Var[fun x : ℝ => x; ν n H l] ≤ V n ^ 2)
    {pick : (n : ℕ) → (Move K I × Fin (M n) → ℝ) → Move K I} (mp : ∀ n, @Measurable _ _ _ ⊤ (pick n)) (hp : ∀ n (x : Move K I × Fin (M n) → ℝ) l, ∑ i, x (pick n x, i) ≤ ∑ i, x (l, i)) :
    (∀ n H, ∑ l, sampled ν M pick n H l = 1) ∧ ∀ n H, (∀ l, ENNReal.ofReal (∫ x, x ∂ν (n + 1) H l) = bet G μ w s l.1 n H (now s H l)) → ∀ l',
      ∑ l, sampled ν M pick (n + 1) H l * bet G μ w s l.1 n H (now s H l) ≤ bet G μ w s l'.1 n H (now s H l') + ENNReal.ofReal (2 * V (n + 1) * √(Fintype.card (Move K I) / M (n + 1))) := by
  let _ : MeasurableSpace (Move K I) := ⊤
  have : MeasurableSingletonClass (Move K I) := ⟨fun _ => trivial⟩
  refine ⟨fun n H => ?_, fun n H hm l' => ?_⟩
  · have h := measure_biUnion_finset (μ := Measure.pi fun p : Move K I × Fin (M n) => ν n H p.1) (s := Finset.univ) (f := fun l => pick n ⁻¹' {l})
      (fun a _ b _ hab => Set.disjoint_left.2 fun x hx hx' => hab (hx.symm.trans hx')) fun l _ => mp n (measurableSet_singleton l)
    simp only [sampled]
    rw [← h, show ⋃ l ∈ Finset.univ, pick n ⁻¹' {l} = Set.univ from Set.eq_univ_of_forall fun x => by simp, measure_univ]
  · have h := sample_least (hM (n + 1)) (hV (n + 1)) (ν (n + 1) H) (h0 _ _) (h2 _ _) (hvar _ _) (mp (n + 1)) (hp (n + 1)) l'
    simp only [hm] at h
    refine h.trans ?_
    rw [ENNReal.ofReal_add (integral_nonneg_of_ae (h0 _ _ _)) (by have := hV (n + 1); positivity), hm]

/-- So the agent that chooses by simulation loses at most the sum of these errors, over its checks, more than each candidate. -/
theorem sampled_le (hw : ∀ c H, ∑ i, w c H i = 1) {checks : Finset ℕ} {ν : ℕ → Hist J Y → Move K I → Measure ℝ} [∀ n H l, IsProbabilityMeasure (ν n H l)] {M : ℕ → ℕ} (hM : ∀ n, 0 < M n) {V : ℕ → ℝ}
    (hV : ∀ n, 0 ≤ V n) (h0 : ∀ n H l, ∀ᵐ x ∂ν n H l, 0 ≤ x) (h2 : ∀ n H l, MemLp (fun x : ℝ => x) 2 (ν n H l)) (hvar : ∀ n H l, Var[fun x : ℝ => x; ν n H l] ≤ V n ^ 2) {N : ℕ} (hN : N ∈ checks)
    (hmean : ∀ n H l, n + 1 ∈ checks → H.length + (n + 1) = N → IsProbabilityMeasure (G.belief μ H) → ENNReal.ofReal (∫ x, x ∂ν (n + 1) H l) = bet G μ w s l.1 n H (now s H l))
    {pick : (n : ℕ) → (Move K I × Fin (M n) → ℝ) → Move K I} (mp : ∀ n, @Measurable _ _ _ ⊤ (pick n)) (hp : ∀ n (x : Move K I × Fin (M n) → ℝ) l, ∑ i, x (pick n x, i) ≤ ∑ i, x (l, i)) (c0 c : K) :
    ∫⁻ θ, mixed G w s checks (sampled ν M pick) c0 N θ ∂μ ≤ ∫⁻ θ, G.loss (w c) (s c) N [] θ ∂μ +
      ∑ n ∈ (Finset.range N).filter (· + 1 ∈ checks), ENNReal.ofReal (2 * V (n + 1) * √(Fintype.card (Move K I) / M (n + 1))) := by
  obtain ⟨a, b⟩ := sampled_fits (G := G) (μ := μ) (w := w) (s := s) hM hV h0 h2 hvar mp hp
  exact mixed_le (ε := fun n => ENNReal.ofReal (2 * V n * √(Fintype.card (Move K I) / M n))) hw a hN (fun n H hn hH hP l' => b n H (fun l => hmean n H l hn hH hP) l') c0 c

end Sampled

/-! ### 4. A rate for optimism: act on the best world that is still plausible -/

/-- A slow function of a ratio: itself up to `1`, `1 + log` above. -/
noncomputable def slow (y : ℝ) : ℝ := if y ≤ 1 then y else 1 + Real.log y

lemma slow_le {y : ℝ} : slow y ≤ y := by
  unfold slow; split_ifs with h
  · exact le_rfl
  · have := Real.log_le_sub_one_of_pos (by linarith : 0 < y); linarith

lemma slow_nonneg {y : ℝ} (hy : 0 ≤ y) : 0 ≤ slow y := by
  unfold slow; split_ifs with h
  · exact hy
  · have := Real.log_nonneg (by linarith : 1 ≤ y); linarith

lemma slow_mono {x y : ℝ} (h : x ≤ y) : slow x ≤ slow y := by
  by_cases hy : y ≤ 1
  · simpa [slow, hy, h.trans hy] using h
  · by_cases hx1 : x ≤ 1
    · have := Real.log_nonneg (by linarith : 1 ≤ y)
      simp only [slow, hx1, hy, ite_true, ite_false]; linarith
    · have := Real.log_le_log (by linarith : 0 < x) h
      simp only [slow, hx1, hy, ite_false]; linarith

/-- Tangent line: a factor `r` moves `slow` by at most `min x 1 * (r - 1)`. -/
lemma slow_mul {x r : ℝ} (hr : 0 ≤ r) : slow (x * r) + min x 1 ≤ slow x + min x 1 * r := by
  by_cases h : x ≤ 1
  · rw [min_eq_left h, show slow x = x by simp [slow, h]]
    linarith [slow_le (y := x * r)]
  · push Not at h
    have x0 : 0 < x := by linarith
    rw [min_eq_right h.le, show slow x = 1 + Real.log x by simp [slow, h]]
    by_cases h2 : x * r ≤ 1
    · rw [show slow (x * r) = x * r by simp [slow, h2]]
      have h3 := Real.one_sub_inv_le_log_of_pos x0
      have h4 : r * (x - 1) ≤ 1 - x⁻¹ := by
        have : r ≤ x⁻¹ := by rw [← one_div, le_div_iff₀ x0]; linarith
        calc r * (x - 1) ≤ x⁻¹ * (x - 1) := mul_le_mul_of_nonneg_right this (by linarith)
          _ = _ := by field_simp
      linarith
    · have r0 : 0 < r := by
        rcases hr.eq_or_lt with h0 | h0
        · rw [← h0, mul_zero] at h2; exact absurd zero_le_one h2
        · exact h0
      rw [show slow (x * r) = 1 + Real.log (x * r) by simp [slow, h2], Real.log_mul x0.ne' r0.ne']
      linarith [Real.log_le_sub_one_of_pos r0]

variable {Θ J Y Pl : Type*}
variable [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J]

section Rate
variable (G : World Θ J Y Pl) (gain : Pl → (J → Option Y) → ℝ≥0∞)

/-- Expected pay of plan `σ` in world `θ`, if an episode that shows `o` pays `gain σ o`. -/
noncomputable def income (σ : Pl) (θ : Θ) : ℝ≥0∞ := ∫⁻ u, gain σ ((G.tree σ).seen u) ∂G.draw θ

/-- Pay of the best plan for the world. -/
noncomputable def top (θ : Θ) : ℝ≥0∞ := ⨆ σ, income G gain σ θ

/-- Likelihood ratio of `θ'` to `θ` for what an episode under `σ` shows. -/
noncomputable def tilt (σ : Pl) (θ θ' : Θ) (u : J → Y) : ℝ≥0∞ := odds G ((G.tree σ).seen u) θ' / odds G ((G.tree σ).seen u) θ

/-- How alike two worlds look under plan `σ`: the mean root of the likelihood ratio, at most `1`. -/
noncomputable def alike (σ : Pl) (θ θ' : Θ) : ℝ≥0∞ := ∫⁻ u, tilt G σ θ θ' u ^ (1 / 2 : ℝ) ∂G.draw θ

/-- One of two things holds: the plan pays in `θ'` no more than in `θ`, or it tells the two apart by at least `γ`. -/
def Tells (γ : ℝ≥0∞) : Prop := ∀ σ θ θ', income G gain σ θ' ≤ income G gain σ θ ∨ alike G σ θ θ' + γ ≤ 1

/-- World `θ` is plausible at level `Λ` if none makes the history more than `Λ` times as likely. -/
def Plausible (Λ : ℝ≥0∞) (H : Hist J Y) (θ : Θ) : Prop := ∀ θ', G.like H θ' ≤ Λ * G.like H θ

/-- The optimistic rule: take the plausible world whose best plan pays most, and follow that plan. The level `Λ` may depend on the episodes left. The rule does not read a prior. -/
structure Optimist (Λ : ℕ → ℝ≥0∞) (N : ℕ) where
  aim : Hist J Y → Θ
  act : Hist J Y → Pl
  fair : ∀ H, Plausible G (Λ (N - H.length)) H (aim H)
  high : ∀ H θ, Plausible G (Λ (N - H.length)) H θ → top G gain θ ≤ top G gain (aim H)
  best : ∀ H, income G gain (act H) (aim H) = top G gain (aim H)

variable {G gain}

lemma odds_ne_top (o : J → Option Y) (θ : Θ) : odds G o θ ≠ ∞ := by
  refine (lt_of_le_of_lt (Finset.prod_le_one fun j _ => ?_) ENNReal.one_lt_top).ne
  cases o j with
  | none => exact le_rfl
  | some y => exact prob_le_one

lemma odds_pos (σ : Pl) (θ : Θ) : ∀ᵐ u ∂G.draw θ, odds G ((G.tree σ).seen u) θ ≠ 0 := by
  rw [ae_iff]
  have e : ∫⁻ u, (if odds G ((G.tree σ).seen u) θ = 0 then 1 else 0) ∂G.draw θ = 0 := by
    rw [split (G.tree σ) (g := fun u => if odds G ((G.tree σ).seen u) θ = 0 then 1 else 0) fun u u' h => by simp only [h]]
    refine tsum_eq_zero_iff.2 fun o => ?_
    simp only [rep_seen]
    split_ifs with h <;> simp [h]
  refine Eq.trans ?_ e
  rw [← lintegral_indicator_one (Set.to_countable _).measurableSet]
  exact lintegral_congr fun u => by simp [Set.indicator]

/-- A change of world, for quantities that depend on what is seen. -/
lemma tilt_mean (σ : Pl) (θ θ' : Θ) {g : (J → Y) → ℝ≥0∞} (hg : ∀ u u', (G.tree σ).seen u = (G.tree σ).seen u' → g u = g u') :
    ∫⁻ u, tilt G σ θ θ' u * g u ∂G.draw θ ≤ ∫⁻ u, g u ∂G.draw θ' := by
  rw [split (G.tree σ) hg θ', split (G.tree σ) (g := fun u => tilt G σ θ θ' u * g u) (fun u u' h => by simp only [tilt, h, hg u u' h]) θ]
  refine tsum_le_tsum fun o => ?_
  simp only [tilt, rep_seen]
  rw [← mul_assoc]
  exact mul_le_mul_left ENNReal.mul_div_le _

lemma tilt_one (σ : Pl) (θ θ' : Θ) : ∫⁻ u, tilt G σ θ θ' u ∂G.draw θ ≤ 1 := by
  simpa using tilt_mean (G := G) σ θ θ' (g := fun _ => 1) fun _ _ _ => rfl

lemma half_le (r : ℝ≥0∞) : 2 * r ^ (1 / 2 : ℝ) ≤ 1 + r := by
  have h : r = (r ^ (1 / 2 : ℝ)) ^ 2 := by rw [← ENNReal.rpow_natCast, ← ENNReal.rpow_mul]; norm_num
  conv_rhs => rw [h]
  clear h
  generalize r ^ (1 / 2 : ℝ) = x
  by_cases hx : x = ∞
  · simp [hx]
  · lift x to NNReal using hx
    norm_cast
    have := sq_nonneg ((x : ℝ) - 1)
    rw [← NNReal.coe_le_coe]; push_cast; nlinarith

lemma alike_le (σ : Pl) (θ θ' : Θ) : alike G σ θ θ' ≤ 1 := by
  have h : 2 * alike G σ θ θ' ≤ 2 := by
    rw [alike, ← lintegral_const_mul _ Measurable.of_discrete]
    refine (lintegral_mono fun u => half_le _).trans ?_
    rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one, ← one_add_one_eq_two]
    exact add_le_add le_rfl (tilt_one σ θ θ')
  calc _ = 2⁻¹ * (2 * alike G σ θ θ') := by rw [← mul_assoc, ENNReal.inv_mul_cancel two_ne_zero ENNReal.ofNat_ne_top, one_mul]
    _ ≤ 2⁻¹ * 2 := mul_le_mul_right h _
    _ = 1 := ENNReal.inv_mul_cancel two_ne_zero ENNReal.ofNat_ne_top

/-- **Only equal laws look alike.** If the two worlds are not told apart at all under `σ`, the plan pays the same in both. -/
lemma income_of_alike {σ : Pl} {θ θ' : Θ} (h : ¬ alike G σ θ θ' < 1) : income G gain σ θ' = income G gain σ θ := by
  have a1 : alike G σ θ θ' = 1 := le_antisymm (alike_le σ θ θ') (not_lt.1 h)
  -- the gap between the two means is the mean of a square
  have m : ∀ {f : (J → Y) → ℝ≥0∞}, Measurable f := fun {f} => Measurable.of_discrete
  have e1 : ∫⁻ u, ((1 + tilt G σ θ θ' u) - 2 * tilt G σ θ θ' u ^ (1 / 2 : ℝ)) ∂G.draw θ = 0 := by
    rw [lintegral_sub m, lintegral_const_mul _ m]
    · rw [show ∫⁻ u, tilt G σ θ θ' u ^ (1 / 2 : ℝ) ∂G.draw θ = 1 from a1, lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one, mul_one]
      refine tsub_eq_zero_of_le ?_
      rw [← one_add_one_eq_two]; exact add_le_add le_rfl (tilt_one σ θ θ')
    · rw [lintegral_const_mul _ m, show ∫⁻ u, tilt G σ θ θ' u ^ (1 / 2 : ℝ) ∂G.draw θ = 1 from a1]; simp
    · exact Filter.Eventually.of_forall fun u => half_le _
  have e2 : ∀ᵐ u ∂G.draw θ, tilt G σ θ θ' u = 1 := by
    filter_upwards [(lintegral_eq_zero_iff m).1 e1, odds_pos (G := G) σ θ] with u hu h0
    have ht : tilt G σ θ θ' u ≠ ∞ := ENNReal.div_ne_top (odds_ne_top _ _) h0
    have h1 : 1 + tilt G σ θ θ' u ≤ 2 * tilt G σ θ θ' u ^ (1 / 2 : ℝ) := tsub_eq_zero_iff_le.1 hu
    have h2 : tilt G σ θ θ' u = (tilt G σ θ θ' u ^ (1 / 2 : ℝ)) ^ 2 := by rw [← ENNReal.rpow_natCast, ← ENNReal.rpow_mul]; norm_num
    have hx : tilt G σ θ θ' u ^ (1 / 2 : ℝ) ≠ ∞ := ENNReal.rpow_ne_top_of_nonneg (by norm_num) ht
    rw [h2] at h1 ⊢
    rw [← h2] at h1
    generalize tilt G σ θ θ' u ^ (1 / 2 : ℝ) = x at *
    lift x to NNReal using hx
    rw [h2] at h1
    norm_cast at h1 ⊢
    have h3 : (1 : ℝ) + (x : ℝ) ^ 2 ≤ 2 * x := by exact_mod_cast h1
    have : (x : ℝ) = 1 := by nlinarith [sq_nonneg ((x : ℝ) - 1)]
    have : x = 1 := by exact_mod_cast this
    simp [this]
  -- so the laws of what is seen agree
  have e3 : ∀ o : Set.range (G.tree σ).seen, odds G (o : J → Option Y) θ ≤ odds G (o : J → Option Y) θ' := fun o => by
    by_cases h0 : odds G (o : J → Option Y) θ = 0
    · rw [h0]; exact zero_le
    · have hu : ∃ u, (G.tree σ).seen u = o ∧ tilt G σ θ θ' u = 1 := by
        by_contra hc
        push Not at hc
        have : G.draw θ {u | (G.tree σ).seen u = (G.tree σ).seen (rep o)} = 0 := by
          refine measure_mono_null (fun u hu => ?_) (ae_iff.1 e2)
          exact hc u (by rw [show (G.tree σ).seen u = _ from hu, rep_seen])
        rw [seen_odds, rep_seen] at this; exact h0 this
      obtain ⟨u, hu, ht⟩ := hu
      rw [tilt, hu, ENNReal.div_eq_one_iff h0 (odds_ne_top _ _)] at ht
      exact ht.ge
  have s1 : ∀ θ, ∑' o : Set.range (G.tree σ).seen, odds G (o : J → Option Y) θ = 1 := fun θ => by
    have := split (G := G) (G.tree σ) (g := fun _ => 1) (fun _ _ _ => rfl) θ
    simpa using this.symm
  have e4 : ∀ o : Set.range (G.tree σ).seen, odds G (o : J → Option Y) θ' = odds G (o : J → Option Y) θ := fun o => by
    refine le_antisymm ?_ (e3 o)
    by_contra hc
    push Not at hc
    have := ENNReal.tsum_lt_tsum (f := fun o : Set.range (G.tree σ).seen => odds G (o : J → Option Y) θ) (g := fun o => odds G (o : J → Option Y) θ') (by rw [s1]; simp) e3 hc
    rw [s1, s1] at this; exact lt_irrefl _ this
  have hg : ∀ u u', (G.tree σ).seen u = (G.tree σ).seen u' → gain σ ((G.tree σ).seen u) = gain σ ((G.tree σ).seen u') := fun u u' h => by rw [h]
  rw [income, income, split _ hg, split _ hg]
  exact tsum_congr fun o => by rw [e4 o]

/-- If the visits of a plan have the same laws in both worlds, but for one target `j` that it is sure to visit, the two worlds look as alike as at `j`. -/
lemma alike_one {σ : Pl} {θ θ' : Θ} {j : J} (h : ∀ᵐ u ∂G.draw θ, j ∈ (G.tree σ).visit u ∧ ∀ i ∈ (G.tree σ).visit u, i ≠ j → G.lik i θ = G.lik i θ') :
    alike G σ θ θ' ≤ ∑' y, (G.lik j θ {y} * G.lik j θ' {y}) ^ (1 / 2 : ℝ) := by
  have e1 : alike G σ θ θ' = ∫⁻ u, (G.lik j θ' {u j} / G.lik j θ {u j}) ^ (1 / 2 : ℝ) ∂G.draw θ := by
    refine lintegral_congr_ae ?_
    filter_upwards [h, odds_pos (G := G) σ θ] with u hu h0
    congr 1
    have f : ∀ θ, odds G ((G.tree σ).seen u) θ = G.lik j θ {u j} * ∏ i ∈ Finset.univ.erase j, ((G.tree σ).seen u i).elim 1 fun y => G.lik i θ {y} := fun θ => by
      rw [odds, ← Finset.mul_prod_erase _ _ (Finset.mem_univ j), Tree.seen_mem hu.1]; rfl
    have g : ∏ i ∈ Finset.univ.erase j, ((G.tree σ).seen u i).elim 1 (fun y => G.lik i θ' {y}) = ∏ i ∈ Finset.univ.erase j, ((G.tree σ).seen u i).elim 1 fun y => G.lik i θ {y} :=
      Finset.prod_congr rfl fun i hi => by
        by_cases hv : i ∈ (G.tree σ).visit u
        · rw [hu.2 i hv (Finset.ne_of_mem_erase hi)]
        · rw [Tree.seen_not hv]; rfl
    rw [f] at h0
    have R0 := right_ne_zero_of_mul h0
    have RT : ∏ i ∈ Finset.univ.erase j, ((G.tree σ).seen u i).elim 1 (fun y => G.lik i θ {y}) ≠ ∞ := by
      refine (lt_of_le_of_lt (Finset.prod_le_one fun i _ => ?_) ENNReal.one_lt_top).ne
      cases (G.tree σ).seen u i with
      | none => exact le_rfl
      | some y => exact prob_le_one
    rw [tilt, f, f, g, ENNReal.mul_div_mul_right _ _ R0 RT]
  rw [e1, World.draw, (measurePreserving_eval (fun j => G.lik j θ) j).lintegral_comp (f := fun y => (G.lik j θ' {y} / G.lik j θ {y}) ^ (1 / 2 : ℝ)) Measurable.of_discrete, lintegral_countable']
  refine tsum_le_tsum fun y => ?_
  by_cases h0 : G.lik j θ {y} = 0
  · simp [h0]
  · refine le_of_eq ?_
    have hT : G.lik j θ {y} ≠ ∞ := measure_ne_top _ _
    set d := G.lik j θ {y}
    have hd : d = d ^ (1 / 2 : ℝ) * d ^ (1 / 2 : ℝ) := by rw [← ENNReal.rpow_add _ _ h0 hT]; norm_num
    have h2 : d ^ (1 / 2 : ℝ) ≠ 0 := fun h => h0 (by rw [hd, h, zero_mul])
    have h3 : d ^ (1 / 2 : ℝ) ≠ ∞ := ENNReal.rpow_ne_top_of_nonneg (by norm_num) hT
    rw [ENNReal.div_rpow_of_nonneg _ _ (by norm_num), ENNReal.mul_rpow_of_nonneg _ _ (by norm_num)]
    nth_rw 2 [hd]
    rw [← mul_assoc, ENNReal.div_mul_cancel h2 h3, mul_comm]

/-- With finitely many worlds and plans such a `γ` exists, whatever the worlds are. -/
theorem exists_tells [Finite Θ] [Finite Pl] : ∃ γ : ℝ≥0∞, γ ≠ 0 ∧ γ ≤ 1 ∧ Tells G gain γ := by
  by_cases hne : Nonempty (Pl × Θ × Θ)
  · let g : Pl × Θ × Θ → ℝ≥0∞ := fun p => if alike G p.1 p.2.1 p.2.2 < 1 then 1 - alike G p.1 p.2.1 p.2.2 else 1
    obtain ⟨p, hp⟩ := Finite.exists_min g
    refine ⟨g p, ?_, ?_, fun σ θ θ' => ?_⟩
    · simp only [g]; split_ifs with h
      · exact (tsub_pos_of_lt h).ne'
      · exact one_ne_zero
    · simp only [g]; split_ifs
      · exact tsub_le_self
      · exact le_rfl
    · by_cases h : alike G σ θ θ' < 1
      · right
        have := hp (σ, θ, θ')
        simp only [g, h, ite_true] at this
        calc _ ≤ alike G σ θ θ' + (1 - alike G σ θ θ') := add_le_add le_rfl this
          _ = 1 := add_tsub_cancel_of_le h.le
      · exact Or.inl (income_of_alike h).le
  · exact ⟨1, one_ne_zero, le_rfl, fun σ θ θ' => absurd ⟨(σ, θ, θ')⟩ hne⟩

end Rate

/-! ### 5. The loss of the optimistic rule in each world -/

/-- The mean of `slow` falls by what the factor falls short of one. -/
lemma slow_step {Ω : Type*} [MeasurableSpace Ω] [Countable Ω] [MeasurableSingletonClass Ω] {P : Measure Ω} [IsProbabilityMeasure P] {f : Ω → ℝ≥0∞} (hf : ∀ᵐ u ∂P, f u ≠ ∞) {x : ℝ} (hx : 0 ≤ x)
    {γ : ℝ≥0∞} (h1 : ∫⁻ u, f u ∂P ≤ 1) (hγ : 1 ≤ x → ∫⁻ u, f u ∂P + γ ≤ 1) :
    ∫⁻ u, ENNReal.ofReal (slow (x * (f u).toReal)) ∂P + (if 1 ≤ x then γ else 0) ≤ ENNReal.ofReal (slow x) := by
  set A := ∫⁻ u, ENNReal.ofReal (slow (x * (f u).toReal)) ∂P
  set c := ENNReal.ofReal (min x 1) with hc
  have cT : c ≠ ∞ := ENNReal.ofReal_ne_top
  have m0 : 0 ≤ min x 1 := le_min hx zero_le_one
  have key : A + c ≤ ENNReal.ofReal (slow x) + c * ∫⁻ u, f u ∂P := by
    have : ∫⁻ u, (ENNReal.ofReal (slow (x * (f u).toReal)) + c) ∂P ≤ ∫⁻ u, (ENNReal.ofReal (slow x) + c * f u) ∂P := by
      refine lintegral_mono_ae (hf.mono fun u hu => ?_)
      have r0 : 0 ≤ (f u).toReal := ENNReal.toReal_nonneg
      conv_rhs => rw [← ENNReal.ofReal_toReal hu]
      rw [hc, ← ENNReal.ofReal_add (slow_nonneg (mul_nonneg hx r0)) m0, ← ENNReal.ofReal_mul m0, ← ENNReal.ofReal_add (slow_nonneg hx) (mul_nonneg m0 r0)]
      exact ENNReal.ofReal_le_ofReal (slow_mul r0)
    rw [lintegral_add_right _ measurable_const, lintegral_add_left measurable_const, lintegral_const, lintegral_const, measure_univ, mul_one, mul_one,
      lintegral_const_mul _ Measurable.of_discrete] at this
    exact this
  split_ifs with h
  · have c1 : c = 1 := by rw [hc, min_eq_right h, ENNReal.ofReal_one]
    rw [c1, one_mul] at key
    set F := ∫⁻ u, f u ∂P
    have FT : F ≠ ∞ := (h1.trans_lt ENNReal.one_lt_top).ne
    refine (ENNReal.add_le_add_iff_right FT).1 ?_
    calc A + γ + F = A + (F + γ) := by ring
      _ ≤ A + 1 := add_le_add le_rfl (hγ h)
      _ ≤ _ := key
  · rw [add_zero]
    refine (ENNReal.add_le_add_iff_right cT).1 (key.trans (add_le_add le_rfl ?_))
    exact (mul_le_mul_right h1 c).trans (mul_one c).le

section Loss
variable [Fintype Θ] {G : World Θ J Y Pl} {gain : Pl → (J → Option Y) → ℝ≥0∞}

/-- How likely `θ'` makes the history, over how likely `θ` makes it. -/
noncomputable def ratio (G : World Θ J Y Pl) (H : Hist J Y) (θ θ' : Θ) : ℝ≥0∞ := G.like H θ' / G.like H θ

lemma ratio_append (H : Hist J Y) (σ : Pl) (θ θ' : Θ) (u : J → Y) :
    ratio G (H ++ [(G.tree σ).seen u]) θ θ' = ratio G H θ θ' * tilt G σ θ θ' u := by
  have t : ∀ θ, G.like H θ ≠ ∞ := fun θ => ((like_le H θ).trans_lt ENNReal.one_lt_top).ne
  simp only [ratio, tilt, like_append]
  exact (ENNReal.mul_div_mul_comm (Or.inr (odds_ne_top _ _)) (Or.inl (t θ)))

/-- **What optimism loses in each world.** `cost` is the pay of the best plan less the pay of the plan taken, at most `B`. The level of the plausible worlds grows with the episodes left. -/
theorem optimist_loss (hcost : ∀ σ θ, G.cost σ θ = top G gain θ - income G gain σ θ) {B γ : ℝ≥0∞} (hB : ∀ σ θ, G.cost σ θ ≤ B) (hγ : Tells G gain γ)
    {Λ : ℕ → ℝ≥0∞} (hΛ : Monotone Λ) (h1 : ∀ n, 1 ≤ Λ n) (hT : ∀ n, Λ n ≠ ∞) {N : ℕ} (D : Optimist G gain Λ N) (θ : Θ) :
    γ * plain G D.act N [] θ ≤ γ * B * Fintype.card Θ * ∑ j ∈ Finset.range N, (Λ (j + 1))⁻¹ + B * Fintype.card Θ * ENNReal.ofReal (1 + Real.log (Λ N).toReal / 2) := by
  set S : ℕ → Hist J Y → Θ → ℝ≥0∞ := fun n H θ' => ENNReal.ofReal (slow ((Λ n * ratio G H θ θ') ^ (1 / 2 : ℝ)).toReal) with hS
  have go : ∀ n H, H.length + n = N → G.like H θ ≠ 0 →
      γ * plain G D.act n H θ ≤ γ * B * (∑ θ', ratio G H θ θ') * ∑ j ∈ Finset.range n, (Λ (j + 1))⁻¹ + B * ∑ θ', S n H θ' := by
    intro n
    induction n with
    | zero => intro H _ _; simp [plain, World.loss, World.total]
    | succ n ih =>
      intro H hH hL
      set σ := D.act H with hσ
      have hn : N - H.length = n + 1 := by omega
      have LT : ∀ θ', G.like H θ' ≠ ∞ := fun θ' => ((like_le H θ').trans_lt ENNReal.one_lt_top).ne
      have RT : ∀ θ', ratio G H θ θ' ≠ ∞ := fun θ' => ENNReal.div_ne_top (LT θ') hL
      have ndis : ∀ {f : (J → Y) → ℝ≥0∞}, Measurable f := fun {f} => Measurable.of_discrete
      -- the loss unfolds
      have e : plain G D.act (n + 1) H θ = G.cost σ θ + ∫⁻ u, plain G D.act n (H ++ [(G.tree σ).seen u]) θ ∂G.draw θ := by
        simp only [plain, World.loss, World.total, Fintype.sum_unique, one_mul]
        rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one]
      -- the episodes after this one
      have later : γ * ∫⁻ u, plain G D.act n (H ++ [(G.tree σ).seen u]) θ ∂G.draw θ ≤
          γ * B * (∑ θ', ratio G H θ θ') * ∑ j ∈ Finset.range n, (Λ (j + 1))⁻¹ + B * ∑ θ', ∫⁻ u, S n (H ++ [(G.tree σ).seen u]) θ' ∂G.draw θ := by
        rw [← lintegral_const_mul _ ndis]
        refine (lintegral_mono_ae ((odds_pos (G := G) σ θ).mono fun u hu => ih _ (by simp; omega) (by rw [like_append]; exact mul_ne_zero hL hu))).trans ?_
        rw [lintegral_add_left ndis, lintegral_mul_const _ ndis, lintegral_const_mul _ ndis, lintegral_const_mul _ ndis, lintegral_finsetSum _ fun _ _ => ndis, lintegral_finsetSum _ fun _ _ => ndis]
        refine add_le_add (mul_le_mul_left (mul_le_mul_right (Finset.sum_le_sum fun θ' _ => ?_) _) _) le_rfl
        simp only [ratio_append]
        rw [lintegral_const_mul _ ndis]
        exact (mul_le_mul_right (tilt_one σ θ θ') _).trans (mul_one _).le
      -- the slow function of each ratio does not grow, and falls where the plan tells the worlds apart
      have fall : ∀ θ' (g : ℝ≥0∞), (1 ≤ Λ (n + 1) * ratio G H θ θ' → alike G σ θ θ' + g ≤ 1) →
          ∫⁻ u, S n (H ++ [(G.tree σ).seen u]) θ' ∂G.draw θ + (if 1 ≤ Λ (n + 1) * ratio G H θ θ' then g else 0) ≤ S (n + 1) H θ' := fun θ' g hg => by
        have fin : (Λ (n + 1) * ratio G H θ θ') ^ (1 / 2 : ℝ) ≠ ∞ := ENNReal.rpow_ne_top_of_nonneg (by norm_num) (ENNReal.mul_ne_top (hT _) (RT θ'))
        have iff1 : 1 ≤ ((Λ (n + 1) * ratio G H θ θ') ^ (1 / 2 : ℝ)).toReal ↔ 1 ≤ Λ (n + 1) * ratio G H θ θ' := by
          rw [← ENNReal.ofReal_le_iff_le_toReal fin, ENNReal.ofReal_one]
          conv_lhs => rw [← ENNReal.one_rpow (1 / 2 : ℝ)]
          exact ENNReal.rpow_le_rpow_iff (by norm_num)
        have tf : ∀ᵐ u ∂G.draw θ, tilt G σ θ θ' u ^ (1 / 2 : ℝ) ≠ ∞ := (odds_pos (G := G) σ θ).mono fun u hu =>
          ENNReal.rpow_ne_top_of_nonneg (by norm_num) (ENNReal.div_ne_top (odds_ne_top _ _) hu)
        have st := slow_step (P := G.draw θ) tf (x := ((Λ (n + 1) * ratio G H θ θ') ^ (1 / 2 : ℝ)).toReal) ENNReal.toReal_nonneg (γ := g) (alike_le σ θ θ') fun h => hg (iff1.1 h)
        simp only [iff1] at st
        refine le_trans (add_le_add (lintegral_mono_ae (tf.mono fun u hu => ENNReal.ofReal_le_ofReal (slow_mono ?_))) le_rfl) st
        rw [← ENNReal.toReal_mul, ratio_append, ← ENNReal.mul_rpow_of_nonneg _ _ (by norm_num : (0 : ℝ) ≤ 1 / 2), ← mul_assoc]
        refine ENNReal.toReal_mono ?_ (ENNReal.rpow_le_rpow (mul_le_mul_left (mul_le_mul_left (hΛ (Nat.le_succ n)) _) _) (by norm_num))
        rw [ENNReal.mul_rpow_of_nonneg _ _ (by norm_num : (0 : ℝ) ≤ 1 / 2)]
        exact ENNReal.mul_ne_top fin hu
      have still : ∀ θ', ∫⁻ u, S n (H ++ [(G.tree σ).seen u]) θ' ∂G.draw θ ≤ S (n + 1) H θ' := fun θ' => by
        simpa using fall θ' 0 fun _ => by rw [add_zero]; exact alike_le σ θ θ'
      -- this episode
      have now : γ * G.cost σ θ + B * ∑ θ', ∫⁻ u, S n (H ++ [(G.tree σ).seen u]) θ' ∂G.draw θ ≤
          γ * B * (∑ θ', ratio G H θ θ') * (Λ (n + 1))⁻¹ + B * ∑ θ', S (n + 1) H θ' := by
        by_cases hp : Plausible G (Λ (n + 1)) H θ
        · have hi : top G gain θ ≤ income G gain σ (D.aim H) := by rw [hσ, D.best]; exact D.high H θ (by rw [hn]; exact hp)
          rcases hγ σ θ (D.aim H) with h | h
          · rw [hcost, tsub_eq_zero_of_le (hi.trans h), mul_zero, zero_add]
            exact (mul_le_mul_right (Finset.sum_le_sum fun θ' _ => still θ') B).trans le_add_self
          · have big : 1 ≤ Λ (n + 1) * ratio G H θ (D.aim H) := by
              have := D.fair H θ; rw [hn] at this
              rw [ratio, ← mul_div_assoc, ENNReal.le_div_iff_mul_le (Or.inl hL) (Or.inl (LT θ)), one_mul]; exact this
            have f1 := fall (D.aim H) γ fun _ => h
            rw [ite_eq_left big] at f1
            have f2 : γ + ∑ θ', ∫⁻ u, S n (H ++ [(G.tree σ).seen u]) θ' ∂G.draw θ ≤ ∑ θ', S (n + 1) H θ' := by
              rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (D.aim H)), ← Finset.add_sum_erase _ (fun θ' => S (n + 1) H θ') (Finset.mem_univ (D.aim H)), ← add_assoc]
              exact add_le_add ((add_comm _ _).trans_le f1) (Finset.sum_le_sum fun θ' _ => still θ')
            calc _ ≤ B * γ + B * ∑ θ', ∫⁻ u, S n (H ++ [(G.tree σ).seen u]) θ' ∂G.draw θ := add_le_add ((mul_le_mul_right (hB σ θ) γ).trans (mul_comm _ _).le) le_rfl
              _ = B * (γ + ∑ θ', ∫⁻ u, S n (H ++ [(G.tree σ).seen u]) θ' ∂G.draw θ) := (mul_add _ _ _).symm
              _ ≤ B * ∑ θ', S (n + 1) H θ' := mul_le_mul_right f2 B
              _ ≤ _ := le_add_self
        · refine add_le_add ?_ (mul_le_mul_right (Finset.sum_le_sum fun θ' _ => still θ') B)
          unfold Plausible at hp; push Not at hp
          obtain ⟨θ', hθ'⟩ := hp
          have L0 : Λ (n + 1) ≠ 0 := (zero_lt_one.trans_le (h1 _)).ne'
          have one : 1 ≤ (∑ θ', ratio G H θ θ') * (Λ (n + 1))⁻¹ := by
            rw [← div_eq_mul_inv, ENNReal.le_div_iff_mul_le (Or.inl L0) (Or.inl (hT _)), one_mul]
            refine le_trans ?_ (Finset.single_le_sum (f := fun θ' => ratio G H θ θ') (fun _ _ => zero_le) (Finset.mem_univ θ'))
            rw [ratio, ENNReal.le_div_iff_mul_le (Or.inl hL) (Or.inl (LT θ))]; exact hθ'.le
          calc γ * G.cost σ θ ≤ γ * B * 1 := by rw [mul_one]; exact mul_le_mul_right (hB σ θ) γ
            _ ≤ _ := by rw [mul_assoc (γ * B)]; exact mul_le_mul_right one _
      rw [e, mul_add, Finset.sum_range_succ, mul_add]
      calc _ ≤ γ * G.cost σ θ + (γ * B * (∑ θ', ratio G H θ θ') * ∑ j ∈ Finset.range n, (Λ (j + 1))⁻¹ + B * ∑ θ', ∫⁻ u, S n (H ++ [(G.tree σ).seen u]) θ' ∂G.draw θ) := add_le_add le_rfl later
        _ = γ * B * (∑ θ', ratio G H θ θ') * ∑ j ∈ Finset.range n, (Λ (j + 1))⁻¹ + (γ * G.cost σ θ + B * ∑ θ', ∫⁻ u, S n (H ++ [(G.tree σ).seen u]) θ' ∂G.draw θ) := by ring
        _ ≤ _ := (add_le_add le_rfl now).trans_eq (add_assoc _ _ _).symm
  have r1 : ∀ θ', ratio G [] θ θ' = 1 := fun θ' => by simp [ratio, World.like]
  have x1 : 1 ≤ ((Λ N) ^ (1 / 2 : ℝ)).toReal := by
    rw [← ENNReal.ofReal_le_iff_le_toReal (ENNReal.rpow_ne_top_of_nonneg (by norm_num) (hT N)), ENNReal.ofReal_one]
    exact ENNReal.one_le_rpow (h1 N) (by norm_num)
  have s1 : ∀ θ', S N [] θ' = ENNReal.ofReal (1 + Real.log (Λ N).toReal / 2) := fun θ' => by
    simp only [hS, r1, mul_one]
    congr 1
    have pos : 0 < (Λ N).toReal := ENNReal.toReal_pos (zero_lt_one.trans_le (h1 N)).ne' (hT N)
    have lg : Real.log ((Λ N) ^ (1 / 2 : ℝ)).toReal = Real.log (Λ N).toReal / 2 := by rw [← ENNReal.toReal_rpow, Real.log_rpow pos]; ring
    unfold slow
    split_ifs with h
    · have : ((Λ N) ^ (1 / 2 : ℝ)).toReal = 1 := le_antisymm h x1
      rw [← lg, this, Real.log_one, add_zero]
    · rw [lg]
  have := go N [] (by simp) (by simp [World.like])
  simp only [r1, s1, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one] at this
  simpa [mul_assoc] using this

/-- Such a rule exists. -/
lemma exists_optimist [Nonempty Θ] [Finite Pl] [Nonempty Pl] {Λ : ℕ → ℝ≥0∞} (h1 : ∀ n, 1 ≤ Λ n) (N : ℕ) : Nonempty (Optimist G gain Λ N) := by
  have ex : ∀ H : Hist J Y, ∃ θ, Plausible G (Λ (N - H.length)) H θ ∧ ∀ θ', Plausible G (Λ (N - H.length)) H θ' → top G gain θ' ≤ top G gain θ := fun H => by
    obtain ⟨m, hm⟩ := Finite.exists_max fun θ => G.like H θ
    obtain ⟨θ, h, h'⟩ := Set.exists_max_image {θ | Plausible G (Λ (N - H.length)) H θ} (top G gain) (Set.toFinite _)
      ⟨m, fun θ' => (hm θ').trans (by simpa using mul_le_mul_left (h1 (N - H.length)) (G.like H m))⟩
    exact ⟨θ, h, h'⟩
  choose aim h h' using ex
  choose act ha using fun θ => Finite.exists_max fun σ => income G gain σ θ
  exact ⟨⟨aim, fun H => act (aim H), h, h', fun H => le_antisymm (le_iSup (fun σ => income G gain σ (aim H)) _) (iSup_le fun σ => ha _ σ)⟩⟩

end Loss

/-! ### 6. One agent with both guarantees -/

/-- The level of the optimistic rule: one more than the episodes left. -/
noncomputable def level (n : ℕ) : ℝ≥0∞ := n + 1

lemma level_mono : Monotone level := fun _ _ h => add_le_add (Nat.cast_le.2 h) le_rfl
lemma one_le_level (n : ℕ) : 1 ≤ level n := le_add_self
lemma level_ne_top (n : ℕ) : level n ≠ ∞ := ENNReal.add_ne_top.2 ⟨ENNReal.natCast_ne_top n, ENNReal.one_ne_top⟩
lemma level_real (n : ℕ) : (level n).toReal = 1 + n := by rw [level, ENNReal.toReal_add (ENNReal.natCast_ne_top n) ENNReal.one_ne_top]; simp [add_comm]

lemma level_sum (N : ℕ) : ∑ j ∈ Finset.range N, (level (j + 1))⁻¹ ≤ ENNReal.ofReal (Real.log (1 + N)) := by
  induction N with
  | zero => simp
  | succ N ih =>
    have p1 : (0 : ℝ) < 1 + N := by positivity
    have p2 : (0 : ℝ) < 1 + (N + 1 : ℕ) := by positivity
    rw [Finset.sum_range_succ]
    have h : (level (N + 1))⁻¹ = ENNReal.ofReal (1 + (N + 1 : ℕ) : ℝ)⁻¹ := by
      rw [ENNReal.ofReal_inv_of_pos p2, ← level_real, ENNReal.ofReal_toReal (level_ne_top _)]
    have l0 : 0 ≤ Real.log (1 + N) := Real.log_nonneg (by linarith [(Nat.cast_nonneg N : (0 : ℝ) ≤ N)])
    rw [h]
    refine (add_le_add ih le_rfl).trans ?_
    rw [← ENNReal.ofReal_add l0 (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    have k := Real.one_sub_inv_le_log_of_pos (div_pos p2 p1)
    rw [Real.log_div p2.ne' p1.ne', inv_div] at k
    have e : 1 - (1 + (N : ℝ)) / (1 + (N + 1 : ℕ)) = (1 + (N + 1 : ℕ) : ℝ)⁻¹ := by push_cast; field_simp; ring
    linarith

variable {Θ J Y Pl : Type*}
variable [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J]

/-- What the optimistic rule loses at most in each world, over `N` episodes, among `k` worlds. -/
noncomputable def rate (B γ : ℝ≥0∞) (k N : ℕ) : ℝ≥0∞ := B * k * (ENNReal.ofReal (Real.log (1 + N)) + ENNReal.ofReal (1 + Real.log (1 + N) / 2) / γ)

section Both
variable {G : World Θ J Y Pl} {gain : Pl → (J → Option Y) → ℝ≥0∞}

/-- **Optimism has a logarithmic rate** in each of finitely many worlds, episodes included. -/
theorem optimist_rate [Fintype Θ] (hcost : ∀ σ θ, G.cost σ θ = top G gain θ - income G gain σ θ) {B γ : ℝ≥0∞} (hB : ∀ σ θ, G.cost σ θ ≤ B) (g0 : γ ≠ 0) (g1 : γ ≤ 1) (hγ : Tells G gain γ)
    {N : ℕ} (O : Optimist G gain level N) (θ : Θ) : plain G O.act N [] θ ≤ rate B γ (Fintype.card Θ) N := by
  have gT : γ ≠ ∞ := (g1.trans_lt ENNReal.one_lt_top).ne
  have h := optimist_loss hcost hB hγ level_mono one_le_level level_ne_top O θ
  rw [level_real] at h
  have h2 : γ * plain G O.act N [] θ ≤ γ * rate B γ (Fintype.card Θ) N := by
    refine h.trans ((add_le_add (mul_le_mul_right (level_sum N) _) le_rfl).trans_eq ?_)
    rw [rate, mul_add, mul_add, ← mul_assoc, ← mul_assoc, ← mul_assoc]
    congr 1
    rw [mul_comm γ, mul_assoc _ γ, ENNReal.mul_div_cancel g0 gT]
  exact (ENNReal.mul_le_mul_iff_right g0 gT).1 h2

variable (G) in
/-- Chances of the two candidates. `true`: the drawing rule. `false`: the optimistic rule, whose plan does not depend on the draw. -/
noncomputable def chances {ρ : ℝ≥0∞} (D : Draw G ρ) (μ : Measure Θ) (_ : Bool) (H : Hist J Y) : J → ℝ≥0∞ := D.p (G.belief μ H)

/-- Plans of the two candidates. -/
noncomputable def plans {ρ : ℝ≥0∞} (D : Draw G ρ) (h : Hist J Y → Pl) (μ : Measure Θ) (c : Bool) (H : Hist J Y) (j : J) : Pl := if c then D.s (G.belief μ H) j else h H

/-- **Both guarantees.** One agent loses at most `ρ r` times what any other agent loses, for every prior, and at most `rate`, a logarithm of the number of episodes, plus in both cases
what the errors of its choices add. -/
theorem both [Fintype Θ] {ρ : ℝ≥0∞} (D : Draw G ρ) {clock : Finset J} (hk : Clock G clock) {b : ℕ} (hb : ∀ σ, (span G σ).card ≤ b)
    (hcost : ∀ σ θ, G.cost σ θ = top G gain θ - income G gain σ θ) {B γ : ℝ≥0∞} (hB : ∀ σ θ, G.cost σ θ ≤ B) (g0 : γ ≠ 0) (g1 : γ ≤ 1) (hγ : Tells G gain γ)
    {N : ℕ} (O : Optimist G gain level N) (μ : Measure Θ) [IsProbabilityMeasure μ] {checks : Finset ℕ} {r : ℕ → Hist J Y → Move Bool J → ℝ≥0∞} (hr : ∀ n H, ∑ l, r n H l = 1)
    {ε : ℕ → ℝ≥0∞} (hN : N ∈ checks)
    (h : ∀ n H, n + 1 ∈ checks → H.length + (n + 1) = N → IsProbabilityMeasure (G.belief μ H) → ∀ l',
      ∑ l, r (n + 1) H l * bet G μ (chances G D μ) (plans D O.act μ) l.1 n H (now (plans D O.act μ) H l) ≤
        bet G μ (chances G D μ) (plans D O.act μ) l'.1 n H (now (plans D O.act μ) H l') + ε (n + 1)) (c0 : Bool) :
    (∀ (I : Type) [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl),
      ∫⁻ θ, mixed G (chances G D μ) (plans D O.act μ) checks r c0 N θ ∂μ ≤ ρ * b * ∫⁻ θ, G.loss w s N [] θ ∂μ + ∑ n ∈ (Finset.range N).filter (· + 1 ∈ checks), ε (n + 1)) ∧
    ∫⁻ θ, mixed G (chances G D μ) (plans D O.act μ) checks r c0 N θ ∂μ ≤ rate B γ (Fintype.card Θ) N + ∑ n ∈ (Finset.range N).filter (· + 1 ∈ checks), ε (n + 1) := by
  have hw : ∀ c H, ∑ i, chances G D μ c H i = 1 := fun _ H => D.sum _
  refine ⟨fun I _ w hw' s => (mixed_le hw hr hN h c0 true).trans (add_le_add (target_ratio D hk hb hw' s N) le_rfl), (mixed_le hw hr hN h c0 false).trans (add_le_add ?_ le_rfl)⟩
  have e : ∀ θ, G.loss (chances G D μ false) (plans D O.act μ false) N [] θ = plain G O.act N [] θ := fun θ => loss_const (fun H => D.sum _) O.act N [] θ
  simp only [e]
  refine (lintegral_mono fun θ => optimist_rate hcost hB g0 g1 hγ O θ).trans ?_
  rw [lintegral_const, measure_univ, mul_one]

end Both

/-! ### 7. Episodic decision problems -/

section Mdp
variable {S A M : Type*} [Fintype S] [Fintype A] [Fintype M] {T : ℕ} [DecidableEq S] [DecidableEq A] [Nonempty A]
  (lik : Option (Fin T × S × A) → Kernel Θ Y) [∀ j, IsMarkovKernel (lik j)] (nxt : Y → S) (upd : M → S → A → Y → M) (m0 : Y → M) (pay : Y → ℝ≥0∞)

/-- Pay of an episode, read off what it shows. -/
noncomputable def purse (_ : Fin T → M → S → A) (o : Option (Fin T × S × A) → Option Y) : ℝ≥0∞ := ∑ j, (o j).elim 0 pay

lemma income_ret (σ : Fin T → M → S → A) (θ : Θ) : income (mdp lik nxt upd m0 pay) (purse pay) σ θ = ret lik nxt upd m0 pay σ θ := by
  refine lintegral_congr fun u => ?_
  have e : ∀ j, (((mdp lik nxt upd m0 pay).tree σ).seen u j).elim 0 pay = if j ∈ ((mdp lik nxt upd m0 pay).tree σ).visit u then pay (u j) else 0 := fun j => by
    unfold Tree.seen; split_ifs <;> rfl
  simp only [purse, e]
  rw [Finset.sum_ite_mem, Finset.univ_inter]
  rfl

lemma steps_card (σ : Fin T → M → S → A) (u : Option (Fin T × S × A) → Y) : ∀ l m x, ((steps nxt upd σ l m x).visit u).card ≤ l.length
  | [], _, _ => by simp [steps, Tree.visit]
  | t :: l, m, x => by
    simp only [steps, Tree.visit, List.length_cons]
    exact (Finset.card_insert_le _ _).trans (Nat.succ_le_succ (steps_card σ u l _ _))

/-- An episode has at most `1 + T` visits, the first state included, and pays no more than as many times the most a visit pays. -/
lemma ret_visits {B : ℝ≥0∞} (hpay : ∀ y, pay y ≤ B) (σ : Fin T → M → S → A) (θ : Θ) : ret lik nxt upd m0 pay σ θ ≤ (1 + T : ℕ) * B := by
  have h : ∀ u : Option (Fin T × S × A) → Y, ∑ j ∈ (mdpTree nxt upd m0 σ).visit u, pay (u j) ≤ (1 + T : ℕ) * B := fun u => by
    refine (Finset.sum_le_sum fun j _ => hpay (u j)).trans ?_
    rw [Finset.sum_const, nsmul_eq_mul]
    refine mul_le_mul_left (Nat.cast_le.2 ?_) _
    refine (Finset.card_insert_le _ _).trans ?_
    have := steps_card nxt upd σ u (List.finRange T) (m0 (u none)) (nxt (u none))
    rw [List.length_finRange] at this
    exact (Nat.succ_le_succ this).trans (by omega)
  exact (lintegral_mono h).trans (by simp)

/-- **Both guarantees inside episodes.** Finitely many worlds with unknown first state, transitions and pay, `T` steps, at most `B` pay at each visit. The agent of `both`, built from the drawing
rule and the optimistic rule, loses at most `(1 + T S A)²` times what any agent loses, for every prior over the worlds, and at most `rate`, of order `log N`. `exists_tells` gives a `γ`. -/
theorem mdp_both [Fintype Θ] {B : ℝ≥0∞} (hB : B ≠ ∞) (hpay : ∀ y, pay y ≤ B) : ∃ D : Draw (mdp lik nxt upd m0 pay) (1 + T * Fintype.card S * Fintype.card A : ℕ),
    D.Tidy ∧ ∀ (γ : ℝ≥0∞) (_ : γ ≠ 0) (_ : γ ≤ 1) (_ : Tells (mdp lik nxt upd m0 pay) (purse pay) γ) (N : ℕ) (O : Optimist (mdp lik nxt upd m0 pay) (purse pay) level N) (μ : Measure Θ) [IsProbabilityMeasure μ] (checks : Finset ℕ)
      (r : ℕ → Hist (Option (Fin T × S × A)) Y → Move Bool (Option (Fin T × S × A)) → ℝ≥0∞) (_ : ∀ n H, ∑ l, r n H l = 1) (ε : ℕ → ℝ≥0∞) (_ : N ∈ checks)
      (_ : ∀ n H, n + 1 ∈ checks → H.length + (n + 1) = N → IsProbabilityMeasure ((mdp lik nxt upd m0 pay).belief μ H) → ∀ l',
        ∑ l, r (n + 1) H l * bet (mdp lik nxt upd m0 pay) μ (chances _ D μ) (plans D O.act μ) l.1 n H (now (plans D O.act μ) H l) ≤
          bet (mdp lik nxt upd m0 pay) μ (chances _ D μ) (plans D O.act μ) l'.1 n H (now (plans D O.act μ) H l') + ε (n + 1)) (c0 : Bool),
      (∀ (I : Type) [Fintype I] (w : Hist (Option (Fin T × S × A)) Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist (Option (Fin T × S × A)) Y → I → Fin T → M → S → A),
        ∫⁻ θ, mixed (mdp lik nxt upd m0 pay) (chances _ D μ) (plans D O.act μ) checks r c0 N θ ∂μ ≤
          ((1 + T * Fintype.card S * Fintype.card A) ^ 2 : ℕ) * ∫⁻ θ, (mdp lik nxt upd m0 pay).loss w s N [] θ ∂μ + ∑ n ∈ (Finset.range N).filter (· + 1 ∈ checks), ε (n + 1)) ∧
      ∫⁻ θ, mixed (mdp lik nxt upd m0 pay) (chances _ D μ) (plans D O.act μ) checks r c0 N θ ∂μ ≤
        rate ((1 + T : ℕ) * B) γ (Fintype.card Θ) N + ∑ n ∈ (Finset.range N).filter (· + 1 ∈ checks), ε (n + 1) := by
  obtain ⟨D, hD⟩ := mdp_draw lik nxt upd m0 pay hB hpay
  have card : Fintype.card (Option (Fin T × S × A)) = 1 + T * Fintype.card S * Fintype.card A := by
    rw [Fintype.card_option, Fintype.card_prod, Fintype.card_prod, Fintype.card_fin]; ring
  refine ⟨D, hD, fun γ g0 g1 hγ N O μ _ checks r hr ε hN h c0 => ?_⟩
  have t := both (r := r) D (mdp_clock lik nxt upd m0 pay) (b := 1 + T * Fintype.card S * Fintype.card A) (fun σ => (Finset.card_le_univ _).trans card.le)
    (gain := purse pay) (fun σ θ => by simp only [top, income_ret]; rfl)
    (B := (1 + T : ℕ) * B) (fun σ θ => tsub_le_self.trans (iSup_le fun σ' => ret_visits lik nxt upd m0 pay hpay σ' θ))
    g0 g1 hγ O μ hr hN h c0
  rwa [← Nat.cast_mul, ← sq] at t

end Mdp

/-! ### 8. An example: two doors and a lamp -/

namespace Lamp

/-- What a visit shows: the next state, a sign, and whether it pays. -/
abbrev Out := Bool × Bool × Bool

/-- `x` with chance `p`, `y` with chance `q`. -/
noncomputable def coin (p q : ℝ≥0∞) (x y : Out) : Measure Out := p • Measure.dirac x + q • Measure.dirac y

lemma coin_prob {p q : ℝ≥0∞} (h : p + q = 1) (x y : Out) : IsProbabilityMeasure (coin p q x y) := ⟨by simp [coin, h]⟩

/-- The world says which door is the good one. Step one: action `true` goes to the lamp, `false` to the doors. Step two at the doors: the action is a door, the good one pays `1` with chance `3/5`,
the other with chance `2/5`. At the lamp: no pay, and a sign that names the good door with chance `19/20`. -/
noncomputable def law : Option (Fin 2 × Bool × Bool) → Bool → Measure Out
  | none, _ => Measure.dirac (false, false, false)
  | some (0, _, a), _ => Measure.dirac (a, false, false)
  | some (1, false, a), θ => if a = θ then coin (3 / 5) (2 / 5) (false, false, true) (false, false, false) else coin (2 / 5) (3 / 5) (false, false, true) (false, false, false)
  | some (1, true, _), θ => coin (19 / 20) (1 / 20) (true, θ, false) (true, !θ, false)

noncomputable def lik (j : Option (Fin 2 × Bool × Bool)) : Kernel Bool Out := Kernel.ofFunOfCountable (law j)

lemma ninth {a b c : ℕ} (h : a + b = c) (hc : c ≠ 0) : (a / c + b / c : ℝ≥0∞) = 1 := by
  rw [← ENNReal.add_div, ← Nat.cast_add, h, ENNReal.div_self (by exact_mod_cast hc) (ENNReal.natCast_ne_top c)]

instance (j) : IsMarkovKernel (lik j) := ⟨fun θ => by
  have a : (3 / 5 + 2 / 5 : ℝ≥0∞) = 1 := by exact_mod_cast ninth (a := 3) (b := 2) (c := 5) rfl (by norm_num)
  have b : (19 / 20 + 1 / 20 : ℝ≥0∞) = 1 := by exact_mod_cast ninth (a := 19) (b := 1) (c := 20) rfl (by norm_num)
  change IsProbabilityMeasure (law j θ)
  rcases j with _ | ⟨t, x, c⟩
  · exact Measure.dirac.isProbabilityMeasure
  · fin_cases t
    · exact Measure.dirac.isProbabilityMeasure
    · cases x
      · change IsProbabilityMeasure (if c = θ then _ else _)
        split_ifs
        · exact coin_prob a _ _
        · exact coin_prob ((add_comm _ _).trans a) _ _
      · exact coin_prob b _ _⟩

/-- Pay of a visit. -/
noncomputable def pay (y : Out) : ℝ≥0∞ := if y.2.2 then 1 else 0

/-- The problem, for plans that act by step and state. -/
noncomputable def game : World Bool (Option (Fin 2 × Bool × Bool)) Out (Fin 2 → Unit → Bool → Bool) := mdp lik (fun y => y.1) (fun _ _ _ _ => ()) (fun _ => ()) pay

lemma coin_at (p q : ℝ≥0∞) (x y z : Out) : coin p q x y {z} = (if x = z then p else 0) + if y = z then q else 0 := by
  simp only [coin, add_apply, smul_apply, smul_eq_mul, Measure.dirac_apply' _ (measurableSet_singleton z), Set.indicator, Set.mem_singleton_iff, Pi.one_apply, mul_ite, mul_one, mul_zero]

/-- Two coins with the same sides. -/
lemma coin_alike (p q p' q' : ℝ≥0∞) {x y : Out} (h : x ≠ y) : ∑' z, (coin p q x y {z} * coin p' q' x y {z}) ^ (1 / 2 : ℝ) = (p * p') ^ (1 / 2 : ℝ) + (q * q') ^ (1 / 2 : ℝ) := by
  rw [tsum_fintype, ← Finset.add_sum_erase _ _ (Finset.mem_univ x), ← Finset.add_sum_erase _ _ (Finset.mem_erase.2 ⟨h.symm, Finset.mem_univ y⟩)]
  rw [Finset.sum_eq_zero fun z hz => ?_, add_zero]
  · simp [coin_at, h, h.symm]
  · have h1 := Finset.ne_of_mem_erase hz
    have h2 := Finset.ne_of_mem_erase (Finset.mem_of_mem_erase hz)
    simp [coin_at, h1.symm, h2.symm]

lemma coin_swap (p q : ℝ≥0∞) (x y : Out) : coin p q x y = coin q p y x := add_comm _ _

lemma root_le {x : ℝ≥0∞} (hx : x ≤ (49 / 100 : ℝ≥0∞) ^ (2 : ℝ)) : x ^ (1 / 2 : ℝ) ≤ 49 / 100 :=
  (ENNReal.rpow_le_rpow hx (by norm_num)).trans_eq (by rw [← ENNReal.rpow_mul]; norm_num)

lemma doors_le : (3 / 5 * (2 / 5) : ℝ≥0∞) ≤ (49 / 100 : ℝ≥0∞) ^ (2 : ℝ) := by
  rw [← ENNReal.toReal_le_toReal (by finiteness) (by finiteness), ← ENNReal.toReal_rpow]
  simp only [ENNReal.toReal_mul, ENNReal.toReal_div, ENNReal.toReal_ofNat, Real.rpow_two]; norm_num

lemma lamp_le : (19 / 20 * (1 / 20) : ℝ≥0∞) ≤ (49 / 100 : ℝ≥0∞) ^ (2 : ℝ) := by
  rw [← ENNReal.toReal_le_toReal (by finiteness) (by finiteness), ← ENNReal.toReal_rpow]
  simp only [ENNReal.toReal_mul, ENNReal.toReal_div, ENNReal.toReal_ofNat, ENNReal.toReal_one, Real.rpow_two]; norm_num

/-- One episode tells the two worlds apart by at least `1 / 50`, whatever the plan. -/
lemma tells : Tells game (purse pay) (1 / 50) := fun σ θ θ' => by
  by_cases hθ : θ' = θ
  · exact Or.inl (by rw [hθ])
  right
  have half : (49 / 100 + 49 / 100 : ℝ≥0∞) + 1 / 50 = 1 := by
    rw [← ENNReal.toReal_eq_toReal_iff' (by finiteness) (by finiteness)]
    rw [ENNReal.toReal_add (by finiteness) (by finiteness), ENNReal.toReal_add (by finiteness) (by finiteness)]
    simp; norm_num
  refine le_trans (add_le_add ?_ le_rfl) half.le
  set a := σ 0 () false with ha
  -- the first state and the first step are certain
  have sure : ∀ᵐ u ∂game.draw θ, u none = (false, false, false) ∧ u (some (0, false, a)) = (a, false, false) := by
    have p1 := (measurePreserving_eval (fun j => lik j θ) none).quasiMeasurePreserving.ae (p := fun y => y = (false, false, false)) (by
      change ∀ᵐ y ∂Measure.dirac (false, false, false), _; rw [ae_dirac_eq]; rfl)
    have p2 := (measurePreserving_eval (fun j => lik j θ) (some (0, false, a))).quasiMeasurePreserving.ae (p := fun y => y = (a, false, false)) (by
      change ∀ᵐ y ∂Measure.dirac (a, false, false), _; rw [ae_dirac_eq]; rfl)
    exact p1.and p2
  have vis : ∀ᵐ u ∂game.draw θ, some (1, a, σ 1 () a) ∈ (game.tree σ).visit u ∧ ∀ i ∈ (game.tree σ).visit u, i ≠ some (1, a, σ 1 () a) → game.lik i θ = game.lik i θ' := by
    filter_upwards [sure] with u hu
    have e : (game.tree σ).visit u = {none, some (0, false, a), some (1, a, σ 1 () a)} := by
      change (mdpTree (fun y : Out => y.1) (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) σ).visit u = _
      simp only [mdpTree, Tree.visit, hu.1, List.finRange_succ, List.finRange_zero, List.map_cons, List.map_nil, steps, ← ha, hu.2]
      rfl
    rw [e]
    refine ⟨by simp, fun i hi hne => ?_⟩
    simp only [Finset.mem_insert, Finset.mem_singleton] at hi
    rcases hi with rfl | rfl | rfl
    · rfl
    · rfl
    · exact absurd rfl hne
  refine (alike_one vis).trans ?_
  have hn : θ' = !θ := by revert hθ; cases θ <;> cases θ' <;> simp
  change ∑' y, (law (some (1, a, σ 1 () a)) θ {y} * law (some (1, a, σ 1 () a)) θ' {y}) ^ (1 / 2 : ℝ) ≤ _
  subst hn
  cases a with
  | true =>
    change ∑' y, (coin (19 / 20) (1 / 20) (true, θ, false) (true, !θ, false) {y} * coin (19 / 20) (1 / 20) (true, !θ, false) (true, !!θ, false) {y}) ^ (1 / 2 : ℝ) ≤ _
    rw [Bool.not_not, coin_swap (19 / 20) (1 / 20) (true, !θ, false), coin_alike _ _ _ _ (by cases θ <;> decide)]
    exact add_le_add (root_le lamp_le) (root_le ((mul_comm _ _).trans_le lamp_le))
  | false =>
    by_cases hc : σ 1 () false = θ
    · have e1 : law (some (1, false, σ 1 () false)) θ = coin (3 / 5) (2 / 5) (false, false, true) (false, false, false) := by
        change (if σ 1 () false = θ then _ else _) = _; rw [ite_eq_left hc]
      have e2 : law (some (1, false, σ 1 () false)) (!θ) = coin (2 / 5) (3 / 5) (false, false, true) (false, false, false) := by
        change (if σ 1 () false = !θ then _ else _) = _; rw [ite_eq_right (by rw [hc]; cases θ <;> decide)]
      rw [e1, e2, coin_alike _ _ _ _ (by decide)]
      exact add_le_add (root_le doors_le) (root_le ((mul_comm _ _).trans_le doors_le))
    · have hc' : σ 1 () false = !θ := by revert hc; cases σ 1 () false <;> cases θ <;> simp
      have e1 : law (some (1, false, σ 1 () false)) θ = coin (2 / 5) (3 / 5) (false, false, true) (false, false, false) := by
        change (if σ 1 () false = θ then _ else _) = _; rw [ite_eq_right hc]
      have e2 : law (some (1, false, σ 1 () false)) (!θ) = coin (3 / 5) (2 / 5) (false, false, true) (false, false, false) := by
        change (if σ 1 () false = !θ then _ else _) = _; rw [ite_eq_left hc']
      rw [e1, e2, coin_alike _ _ _ _ (by decide)]
      exact add_le_add (root_le ((mul_comm _ _).trans_le doors_le)) (root_le doors_le)

/-- **Every hypothesis holds here**, with numbers. For each number of episodes and each prior there is an agent of the kind above, which takes a move with the least expected loss before each episode. It loses
at most `81` times what any agent loses, and at most `300 + 156 log (1 + N)` in the mean. -/
theorem lamp_both : ∃ D : Draw game (9 : ℕ), ∀ (N : ℕ) (μ : Measure Bool) [IsProbabilityMeasure μ], ∃ (O : Optimist game (purse pay) level N)
      (r : ℕ → Hist (Option (Fin 2 × Bool × Bool)) Out → Move Bool (Option (Fin 2 × Bool × Bool)) → ℝ≥0∞),
    (∀ n H, ∑ l, r n H l = 1) ∧
    (∀ n H l', ∑ l, r (n + 1) H l * bet game μ (chances _ D μ) (plans D O.act μ) l.1 n H (now (plans D O.act μ) H l) ≤
      bet game μ (chances _ D μ) (plans D O.act μ) l'.1 n H (now (plans D O.act μ) H l')) ∧
    (∀ (I : Type) [Fintype I] (w : Hist (Option (Fin 2 × Bool × Bool)) Out → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist (Option (Fin 2 × Bool × Bool)) Out → I → Fin 2 → Unit → Bool → Bool),
      ∫⁻ θ, mixed game (chances _ D μ) (plans D O.act μ) (Finset.range (N + 1)) r true N θ ∂μ ≤ 81 * ∫⁻ θ, game.loss w s N [] θ ∂μ) ∧
    ∫⁻ θ, mixed game (chances _ D μ) (plans D O.act μ) (Finset.range (N + 1)) r true N θ ∂μ ≤ ENNReal.ofReal (300 + 156 * Real.log (1 + N)) := by
  obtain ⟨D, -, h⟩ := mdp_both lik (fun y => y.1) (fun (_ : Unit) _ _ _ => ()) (fun _ => ()) pay ENNReal.one_ne_top (B := 1) fun y => by unfold pay; split_ifs <;> simp
  refine ⟨D, fun N μ _ => ?_⟩
  obtain ⟨O⟩ := exists_optimist (G := game) (gain := purse pay) one_le_level N
  obtain ⟨r, hr, hb⟩ := exists_exact (G := game) (μ := μ) (w := chances _ D μ) (s := plans D O.act μ)
  obtain ⟨h1, h2⟩ := h (1 / 50) (by simp) (by rw [ENNReal.div_le_iff (by norm_num) (by norm_num)]; norm_num) tells N O μ (Finset.range (N + 1)) r hr (fun _ => 0) (by simp)
    (fun n H _ _ _ l' => by rw [add_zero]; exact hb n H l') true
  refine ⟨O, r, hr, hb, fun I _ w hw s => ?_, ?_⟩
  · have e := h1 I w hw s
    simp only [Finset.sum_const_zero, add_zero] at e
    refine e.trans (le_of_eq ?_)
    norm_num [game]
  · refine h2.trans (le_of_eq ?_)
    have l0 : 0 ≤ Real.log (1 + N) := Real.log_nonneg (by linarith [(Nat.cast_nonneg N : (0 : ℝ) ≤ N)])
    simp only [rate, Finset.sum_const_zero, add_zero, Fintype.card_bool]
    rw [one_div, div_eq_mul_inv, inv_inv, show (50 : ℝ≥0∞) = ENNReal.ofReal 50 by norm_num, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add l0 (by positivity),
      show ((1 + 2 : ℕ) * 1 * (2 : ℕ) : ℝ≥0∞) = ENNReal.ofReal 6 by norm_num, ← ENNReal.ofReal_mul (by norm_num)]
    congr 1; ring

end Lamp

end Switch
end Target
end Bamdp

#print axioms Bamdp.Target.Switch.mixed_le
#print axioms Bamdp.Target.Switch.relay_le
#print axioms Bamdp.Target.Switch.sample_least
#print axioms Bamdp.Target.Switch.sampled_le
#print axioms Bamdp.Target.Switch.exists_tells
#print axioms Bamdp.Target.Switch.optimist_loss
#print axioms Bamdp.Target.Switch.optimist_rate
#print axioms Bamdp.Target.Switch.both
#print axioms Bamdp.Target.Switch.mdp_both
#print axioms Bamdp.Target.Switch.Lamp.tells
#print axioms Bamdp.Target.Switch.Lamp.lamp_both
