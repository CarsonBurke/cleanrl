import BamdpCritic

/-!
# A critic that a learner can compute

`BamdpCritic` bounds the loss by the errors of a critic. Here the critic is one that a learner has: the loss still expected under its belief if nothing more were learned, less a bonus. How large are its errors, and what is missing from it?

Costs are losses against knowing the world. So "the one world that the memory predicts" is not enough to say what is lost: in that world its best plan loses nothing. The critic needs the mean loss under the belief.

**1. The bonus as a critic.** `forgiven h l b` is `h` times the least of `l σ - b σ` over the plans `σ`, with `l` the expected losses of the next episode, `b` the bonuses and `h` the horizon.
* `forgiven_le_iff`: it claims no more than the least loss `L` exactly if some plan has `l σ ≤ L / h + b σ`.
* `own_loss`, `bonus_loss`: for `2 ^ k ≤ N ≤ 2 ^ (k + 1)` and the share `κ`, loss of the rule ≤ `(4 · loss of any agent + sum of (b S + B / h) + x) / κ`. `B` is what the critic claims above the least loss. `B` and the bonus are charged on the rule's own
  path and only when `S` is drawn; `x`, the error of the shares, is charged at every episode. The errors `b`, `e'` and `e` of `critic_loss` are gone.
* `toll_doubt`, `toll_root`: the bonuses add up to `η Φ + N δ` if they are at most `η` times the fall of a doubt `Φ ≥ 0` plus `δ`, and to `η Φ + N Γ / η` for every `η` if their square is at most `Γ` times the fall. `log det P` with a floor under `P` is meant to be
  such a doubt. That step is not proved here: `World` has countably many outcomes.
So optimism moves everything into the bonus paid on the own path. That is a rate. It is not a factor: the sum of the bonuses is not a multiple of the least loss.

**2. What the critic has to read.** `critic_exact`: a critic without error is the least loss, so it can read less only by being wrong.
* `rows`: rows of bits, a dig costs `c` and shows one, a bet is on the sum of any one row. `rows_critic`, `rows_least`: the number of cells still to be dug in the row that is nearest to done is enough, with no error, for any number of rows.
* `total_blind`: the number of open bits, and so the entropy of the belief, is not enough. Two histories with the same number have least loss 0 and `due' n`.
* `one_step_stuck`: with two cells to a row or more and `c > 1 / 2`, a bonus that is 0 where one step changes no expected loss never digs, and loses `N / 2`.
* `nearest_loss`: any rule that is greedy on the critic of `rows_critic` loses at most `(1 + N r) c |C|`. `doubt_loss`: any rule that is greedy with a bonus `c` for every open cell, needed or not, loses at most `c |R| |C|`.

**3. The horizon.** `scale`, `least_mono`: for a horizon `m` times as long the least loss is between 1 and `m` times as large. So one critic for each doubling is enough, and the bonus that a plan needs, `l σ - L / h`, does not fall when `h` grows.

**4. The repair.** Do not subtract the bonus from the critic. Play out the bonus rule, and other rules, in worlds drawn from the present belief, and let the critic be the least of the losses found.
* `follow_loss`: a rule that always takes the critic's plan `S` needs only that `S` pays for itself up to `d`. Then `γ ^ N · loss ≤ V [] + sum of d`. No other plan, no other agent, no condition on what the critic claims.
* `best_of`: the least of the played out losses of any finite list of rules meets that with `d = 0`. Estimates that are off add their errors on the rule's own path. The comparison is then with the estimate of a rule at the start, not with its true loss.
* `rate_and_factor`: for costs bounded by some `C`, a known `N` and the horizon `2 N`, from every history that can come up, the rule loses in the next `N` episodes at most twice the discounted loss of each rule on the list, and `8 ρ` times that of any agent if one rule on the list
  is within `ρ` of the least discounted loss there.
* `line_ever`, `best_rate`: a rule on the list that loses at most `A + n B` in `n` episodes, for every `n`, gives `2 (A + 2 N B)`. A concave rate lies below its tangent at `2 N`, so this is twice the rate at `2 N`. The rate must hold past `N`: a rule that is good for `N`
  episodes and bad after them is worth nothing to a horizon of `2 N`.

What it does not say. From the start alone, picking the best rule once and keeping it has the same bounds; what replanning adds is that they hold again from every later history. How to find a good list: a rule not on it is not competed with, and a joint clue is fetched
only if some rule on the list fetches it. `best_of` with several scales or an unknown `N` is not covered. A learner sees pay, not loss. For the choice of a plan the difference does not matter, since the pay of the best plan has the same mean under the belief for every
plan (not written out here). To play a rule out it needs worlds drawn from its belief, which it has to have.

Playing out a rule to improve it is old (Bertsekas and Castanon 1999), and so is the best of several (Chang, Givan and Chong 2004). That the value of looking is not concave, so that one look can be worth nothing where several are worth much: Frazier and Powell 2010.
-/

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.Target.Critic

/-! ### Charges on the rule's own path only -/

section Own
variable {Θ J Y Pl I : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I] [Fintype Pl]
variable {G : World Θ J Y Pl} {μ : Measure Θ} [IsProbabilityMeasure μ] {q : Hist J Y → Pl → ℝ≥0∞} {S : Hist J Y → Pl} {V : Hist J Y → ℝ≥0∞}
variable {w : Hist J Y → I → ℝ≥0∞} {s : Hist J Y → I → Pl}

variable (G μ q S) in
/-- Sum of the charges `x` over the episodes in which the rule draws `S`. -/
noncomputable def toll (x : Hist J Y → ℝ≥0∞) (N : ℕ) : ℝ≥0∞ := bill G μ q (fun _ σ => σ) (fun H σ => if σ = S H then x H else 0) N

omit [IsProbabilityMeasure μ] in
lemma toll_pt (p : Pl → ℝ≥0∞) (a : Pl) (v : ℝ≥0∞) : ∑ σ, p σ * (if σ = a then v else 0) = p a * v := by simp

/-- A function of the belief that no plan raises stays below its start, in the mean over the path of any agent. -/
lemma mean_info (hw : ∀ H, ∑ i, w H i = 1) {F : Measure Θ → ℝ≥0∞} (info : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] σ, after G F ν σ ≤ F ν) (t : ℕ) :
    mean G μ w s (fun H _ => F (G.belief μ H)) t ≤ F μ := by
  have := rise_sum (G := G) (μ := μ) (s := s) hw (V := fun H => F (G.belief μ H)) (e := fun _ _ => 0) (fun H h0 σ => by
    have := belief_prob h0
    rw [add_zero]; refine le_trans (le_of_eq ?_) (info (G.belief μ H) σ)
    unfold after; simp only [belief_append μ h0]) t
  simpa [belief_nil, mean, later] using (this.trans (le_of_eq (by simp [belief_nil, show ∀ i, mean G μ w s (fun _ _ => (0 : ℝ≥0∞)) i = 0 from fun i => by
    have := mean_const_le (G := G) (μ := μ) (s := s) hw (f := fun _ _ => 0) (c := 0) (fun _ _ => le_rfl) i
    exact le_antisymm this zero_le])))

/-- **Everything is charged on the rule's own path.** `V` may claim up to `ρ F + B`, where `F` is any function of the belief that no plan raises. The plan `S` loses at most `r V + β` in an episode. -/
theorem own_loss (hq : ∀ H, ∑ σ, q H σ = 1) {F : Measure Θ → ℝ≥0∞} (info : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν] σ, after G F ν σ ≤ F ν)
    {κ r ρ : ℝ≥0∞} {x β B : Hist J Y → ℝ≥0∞}
    (share : ∀ H, mass G μ H ≠ 0 → κ * ∑ σ, q H σ * spend G (G.belief μ H) σ ≤ q H (S H) * spend G (G.belief μ H) (S H) + x H)
    (pays : ∀ H, mass G μ H ≠ 0 → spend G (G.belief μ H) (S H) ≤ r * V H + β H)
    (claim : ∀ H, mass G μ H ≠ 0 → V H ≤ ρ * F (G.belief μ H) + B H) (N : ℕ) :
    κ * ∫⁻ θ, G.loss q (fun _ σ => σ) N [] θ ∂μ ≤ N * r * ρ * F μ + toll G μ q S (fun H => r * B H + β H) N + bill G μ q (fun _ σ => σ) (fun H _ => x H) N := by
  rw [loss_mean, Finset.mul_sum, toll, bill, bill]
  have h1 : ∀ t, κ * mean G μ q (fun _ σ => σ) (now G q fun _ σ => σ) t ≤ r * ρ * F μ + (mean G μ q (fun _ σ => σ) (fun H _ => ∑ σ, q H σ * (if σ = S H then r * B H + β H else 0)) t +
      mean G μ q (fun _ σ => σ) (fun H _ => ∑ σ, q H σ * x H) t) := fun t => by
    rw [← mean_mul _ meas_now]
    refine le_trans ?_ (add_le_add (mul_le_mul_right (mean_info (G := G) (μ := μ) (w := q) (s := fun _ σ => σ) hq info t) (r * ρ)) le_rfl)
    rw [← mean_mul _ fun _ => measurable_const, ← mean_add (fun _ => measurable_const), ← mean_add (fun _ => measurable_const)]
    refine mean_le (fun H => (meas_now H).const_mul _) (fun H => measurable_const) (fun H h0 => ?_) t
    have := belief_prob h0
    rw [lintegral_const_mul _ (meas_now H), mean_now, lintegral_const, measure_univ, mul_one, toll_pt, ← Finset.sum_mul, hq, one_mul]
    have hq1 : q H (S H) ≤ 1 := (Finset.single_le_sum (f := q H) (fun _ _ => zero_le) (Finset.mem_univ _)).trans (hq H).le
    refine (share H h0).trans ?_
    rw [← add_assoc]
    refine add_le_add ?_ le_rfl
    calc q H (S H) * spend G (G.belief μ H) (S H) ≤ q H (S H) * (r * (ρ * F (G.belief μ H) + B H) + β H) := mul_le_mul_right ((pays H h0).trans (add_le_add (mul_le_mul_right (claim H h0) _) le_rfl)) _
      _ = q H (S H) * (r * ρ * F (G.belief μ H)) + q H (S H) * (r * B H + β H) := by ring
      _ ≤ _ := add_le_add (mul_le_of_le_one_left zero_le hq1) le_rfl
  refine (Finset.sum_le_sum fun t _ => h1 t).trans (le_of_eq ?_)
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring

/-- **The critic at the start is a bound that the rule can compute.** `S` pays for itself up to `d`, and no plan raises `V` by more than `e`. No other agent enters. -/
theorem start_loss (hq : ∀ H, ∑ σ, q H σ = 1) {κ γ r c : ℝ≥0∞} (hc : c ≠ ∞) (hV : ∀ H, V H ≤ c) (hr : γ + r = 1) {x d : Hist J Y → ℝ≥0∞} {e : Hist J Y → Pl → ℝ≥0∞}
    (share : ∀ H, mass G μ H ≠ 0 → κ * ∑ σ, q H σ * spend G (G.belief μ H) σ ≤ q H (S H) * spend G (G.belief μ H) (S H) + x H)
    (fall : ∀ H, mass G μ H ≠ 0 → spend G (G.belief μ H) (S H) + γ * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree (S H)).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H + d H)
    (rise : ∀ H, mass G μ H ≠ 0 → ∀ σ, ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H + e H σ) (N : ℕ) :
    κ * ∫⁻ θ, G.loss q (fun _ σ => σ) N [] θ ∂μ ≤ (1 + N * r) * V [] + (toll G μ q S d N + bill G μ q (fun _ σ => σ) e N) + N * r * bill G μ q (fun _ σ => σ) e N + bill G μ q (fun _ σ => σ) (fun H _ => x H) N := by
  have hγ : γ ≤ 1 := hr ▸ le_self_add
  have mV : ∀ H : Hist J Y, Measurable fun _ : Θ => V H := fun _ => measurable_const
  have r1 := rise_sum (μ := μ) (w := q) (s := fun _ σ => σ) hq rise
  have hmono : ∀ {t}, t ≤ N → ∀ f : ℕ → ℝ≥0∞, ∑ i ∈ Finset.range t, f i ≤ ∑ i ∈ Finset.range N, f i := fun h f => Finset.sum_le_sum_of_subset (Finset.range_mono h)
  have mp : ∀ H, Measurable (paid G q S H) := fun H => (G.cost_meas _).const_mul _
  have f1 : ∀ t ≤ N, mean G μ q (fun _ σ => σ) (fun H _ => V H) t ≠ ∞ := fun t _ => ne_top_of_le_ne_top hc (mean_const_le hq (fun H _ => hV H) t)
  have h1 := sum_fall (a := 1) (D := toll G μ q S d N + bill G μ q (fun _ σ => σ) e N) (E := bill G μ q (fun _ σ => σ) e N) (P := mean G μ q (fun _ σ => σ) (paid G q S)) hr f1 (by
    rw [toll, bill, bill, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun t _ => ?_
    rw [one_mul, mean_next, ← mean_mul _ (meas_next V), ← mean_add mp, ← mean_add (fun _ => measurable_const), ← mean_add mV]
    refine mean_le (fun H => (mp H).add ((meas_next V H).const_mul _)) (fun H => measurable_const) (fun H h0 => ?_) t
    have := belief_prob h0
    change ∫⁻ θ, (paid G q S H θ + γ * next G q (fun _ σ => σ) V H θ) ∂G.belief μ H ≤ _
    rw [lintegral_add_left (mp H), lintegral_const_mul _ (meas_next V H), mean_nxt, lintegral_const, measure_univ, mul_one, toll_pt]
    simp only [paid]
    rw [lintegral_const_mul _ (G.cost_meas _)]
    set nx : Pl → ℝ≥0∞ := fun σ => ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H with hnx
    calc q H (S H) * spend G (G.belief μ H) (S H) + γ * ∑ σ, q H σ * nx σ
        = q H (S H) * (spend G (G.belief μ H) (S H) + γ * nx (S H)) + ∑ σ ∈ Finset.univ.erase (S H), γ * (q H σ * nx σ) := by
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (S H)), ← Finset.mul_sum]; ring
      _ ≤ q H (S H) * (V H + d H) + ∑ σ ∈ Finset.univ.erase (S H), q H σ * (V H + e H σ) := by
          refine add_le_add (mul_le_mul_right (fall H h0) _) (Finset.sum_le_sum fun σ _ => ?_)
          exact (mul_le_of_le_one_left zero_le hγ).trans (mul_le_mul_right (rise H h0 σ) _)
      _ = (q H (S H) + ∑ σ ∈ Finset.univ.erase (S H), q H σ) * V H + (q H (S H) * d H + ∑ σ ∈ Finset.univ.erase (S H), q H σ * e H σ) := by
          simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, add_mul]; ring
      _ ≤ V H + (q H (S H) * d H + ∑ σ, q H σ * e H σ) := by
          rw [Finset.add_sum_erase _ _ (Finset.mem_univ (S H)), hq, one_mul]
          exact add_le_add le_rfl (add_le_add le_rfl (Finset.sum_le_sum_of_subset (Finset.erase_subset _ _)))) (by
    intro t ht; rw [mean_zero]; exact (r1 t).trans (add_le_add le_rfl (hmono ht _)))
  rw [mean_zero, one_mul] at h1
  have h2 : κ * ∫⁻ θ, G.loss q (fun _ σ => σ) N [] θ ∂μ ≤ ∑ t ∈ Finset.range N, mean G μ q (fun _ σ => σ) (paid G q S) t + bill G μ q (fun _ σ => σ) (fun H _ => x H) N := by
    rw [loss_mean, Finset.mul_sum, bill, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun t _ => ?_
    rw [← mean_mul _ meas_now, ← mean_add (f := paid G q S) mp]
    refine mean_le (fun H => (meas_now H).const_mul _) (fun H => (mp H).add measurable_const) (fun H h0 => ?_) t
    have := belief_prob h0
    change _ ≤ ∫⁻ θ, (paid G q S H θ + ∑ σ, q H σ * x H) ∂G.belief μ H
    rw [lintegral_const_mul _ (meas_now H), mean_now, lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one, ← Finset.sum_mul, hq, one_mul]
    simp only [paid]
    rw [lintegral_const_mul _ (G.cost_meas _)]
    exact share H h0
  exact h2.trans (add_le_add h1 le_rfl)

/-- **The fall of a doubt pays for a bonus.** `Φ` is a measure of doubt that no plan raises in the mean, and that `S` lowers by `i`. A bonus of at most `η i + δ` adds up to at most `η Φ + N δ`. -/
theorem toll_doubt (hq : ∀ H, ∑ σ, q H σ = 1) {Φ i β : Hist J Y → ℝ≥0∞} {η δ : ℝ≥0∞} (h0 : Φ [] ≠ ∞)
    (own : ∀ H, mass G μ H ≠ 0 → ∫⁻ θ, ∫⁻ u, Φ (H ++ [(G.tree (S H)).seen u]) ∂G.draw θ ∂G.belief μ H + i H ≤ Φ H)
    (rise : ∀ H, mass G μ H ≠ 0 → ∀ σ, ∫⁻ θ, ∫⁻ u, Φ (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H ≤ Φ H)
    (hβ : ∀ H, mass G μ H ≠ 0 → β H ≤ η * i H + δ) (N : ℕ) : toll G μ q S β N ≤ η * Φ [] + N * δ := by
  have r1 : ∀ t, mean G μ q (fun _ σ => σ) (fun H _ => Φ H) t ≠ ∞ := fun t => by
    induction t with
    | zero => rwa [mean_zero]
    | succ t ih =>
      refine ne_top_of_le_ne_top ih ?_
      rw [mean_next]
      refine mean_le (meas_next Φ) (fun _ => measurable_const) (fun H h => ?_) t
      have := belief_prob h
      rw [mean_nxt, lintegral_const, measure_univ, mul_one]
      calc _ ≤ ∑ σ, q H σ * Φ H := Finset.sum_le_sum fun σ _ => mul_le_mul_right (rise H h σ) _
        _ = _ := by rw [← Finset.sum_mul, hq, one_mul]
  have key : ∀ N, mean G μ q (fun _ σ => σ) (fun H _ => Φ H) N + toll G μ q S i N ≤ Φ [] := fun N => by
    induction N with
    | zero => rw [mean_zero]; simp [toll, bill]
    | succ N ih =>
      refine le_trans ?_ ih
      rw [toll, bill, Finset.sum_range_succ, ← bill, ← toll, mean_next, ← add_assoc, add_right_comm]
      refine add_le_add ?_ le_rfl
      rw [← mean_add (meas_next Φ)]
      refine mean_le (fun H => (meas_next Φ H).add measurable_const) (fun _ => measurable_const) (fun H h => ?_) N
      have := belief_prob h
      change ∫⁻ θ, (next G q (fun _ σ => σ) Φ H θ + ∑ σ, q H σ * (if σ = S H then i H else 0)) ∂G.belief μ H ≤ _
      rw [lintegral_add_right _ measurable_const, mean_nxt, lintegral_const, lintegral_const, measure_univ, mul_one, mul_one, toll_pt]
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (S H)), add_right_comm, ← mul_add]
      calc _ ≤ q H (S H) * Φ H + ∑ σ ∈ Finset.univ.erase (S H), q H σ * Φ H := add_le_add (mul_le_mul_right (own H h) _) (Finset.sum_le_sum fun σ _ => mul_le_mul_right (rise H h σ) _)
        _ = Φ H := by rw [Finset.add_sum_erase _ (fun σ => q H σ * Φ H) (Finset.mem_univ (S H)), ← Finset.sum_mul, hq, one_mul]
  calc toll G μ q S β N ≤ ∑ t ∈ Finset.range N, (η * mean G μ q (fun _ σ => σ) (fun H _ => ∑ σ, q H σ * (if σ = S H then i H else 0)) t + δ) := by
        unfold toll bill
        refine Finset.sum_le_sum fun t _ => ?_
        have : δ = mean G μ q (fun _ σ => σ) (fun _ _ => δ) t := by
          have h1 : ∀ t H (θ : Θ), later G q (fun _ σ => σ) (fun _ _ => δ) t H θ = δ := fun t => by
            induction t with
            | zero => intro _ _; rfl
            | succ t ih => intro H θ; simp only [later, ih, lintegral_const, measure_univ, mul_one]; rw [← Finset.sum_mul, hq, one_mul]
          simp [mean, h1]
        rw [this]
        rw [← mean_mul _ (fun _ => measurable_const), ← mean_add (fun _ => measurable_const)]
        refine mean_le (fun _ => measurable_const) (fun _ => measurable_const) (fun H h => ?_) t
        refine lintegral_mono fun θ => ?_
        have hq1 : q H (S H) ≤ 1 := (Finset.single_le_sum (f := q H) (fun _ _ => zero_le) (Finset.mem_univ _)).trans (hq H).le
        rw [toll_pt, toll_pt]
        calc _ ≤ q H (S H) * (η * i H + δ) := mul_le_mul_right (hβ H h) _
          _ = η * (q H (S H) * i H) + q H (S H) * δ := by ring
          _ ≤ _ := add_le_add le_rfl (mul_le_of_le_one_left zero_le hq1)
    _ = η * toll G μ q S i N + N * δ := by rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul]; rfl
    _ ≤ _ := add_le_add (mul_le_mul_right (le_add_self.trans (key N)) _) le_rfl

/-- A bonus whose square is at most `Γ` times the fall of the doubt meets the condition of `toll_doubt` for every `η`. -/
lemma root_split {β Γ i η : ℝ≥0∞} (h0 : η ≠ 0) (h1 : η ≠ ∞) (h : β * β ≤ Γ * i) : β ≤ η * i + Γ / η := by
  by_cases hβ : β ≤ η * i
  · exact hβ.trans le_self_add
  push Not at hβ
  refine le_trans ?_ le_add_self
  rw [ENNReal.le_div_iff_mul_le (Or.inl h0) (Or.inl h1)]
  by_cases hz : β = 0
  · simp [hz]
  by_cases ht : β = ∞
  · subst ht
    by_contra hn
    push Not at hn
    have hG : Γ ≠ ∞ := hn.ne_top
    have hi : i ≠ ∞ := fun hi => by rw [hi, ENNReal.mul_top h0] at hβ; exact lt_irrefl _ hβ
    exact ENNReal.mul_ne_top hG hi (top_le_iff.1 (by simpa using h))
  refine (ENNReal.mul_le_mul_iff_right hz ht).1 ?_
  calc β * (β * η) = β * β * η := by ring
    _ ≤ Γ * i * η := mul_le_mul_left h _
    _ = Γ * (η * i) := by ring
    _ ≤ Γ * β := mul_le_mul_right hβ.le _
    _ = _ := mul_comm _ _

/-- **Bonuses in standard deviations.** If the square of the bonus is at most `Γ` times the fall of the doubt, the bonuses add up to at most `η Φ + N Γ / η`, for every `η`. The best `η` is `√(N Γ / Φ)`, which makes it `2 √(N Γ Φ)`. -/
theorem toll_root (hq : ∀ H, ∑ σ, q H σ = 1) {Φ i β : Hist J Y → ℝ≥0∞} {η Γ : ℝ≥0∞} (hη : η ≠ 0) (hη' : η ≠ ∞) (h0 : Φ [] ≠ ∞)
    (own : ∀ H, mass G μ H ≠ 0 → ∫⁻ θ, ∫⁻ u, Φ (H ++ [(G.tree (S H)).seen u]) ∂G.draw θ ∂G.belief μ H + i H ≤ Φ H)
    (rise : ∀ H, mass G μ H ≠ 0 → ∀ σ, ∫⁻ θ, ∫⁻ u, Φ (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H ≤ Φ H)
    (hβ : ∀ H, mass G μ H ≠ 0 → β H * β H ≤ Γ * i H) (N : ℕ) : toll G μ q S β N ≤ η * Φ [] + N * (Γ / η) :=
  toll_doubt hq h0 own rise (fun H h => root_split hη hη' (hβ H h)) N

/-! ### The critic of what is expected now, with a bonus -/

/-- **The critic a learner can compute**: `h` times the loss of the next episode under the best plan, each plan forgiven its bonus. `l` are the losses expected under the belief, `b` the bonuses. -/
noncomputable def forgiven (h : ℝ≥0∞) (l b : Pl → ℝ≥0∞) : ℝ≥0∞ := h * ⨅ σ, (l σ - b σ)

lemma forgiven_plan [Nonempty Pl] (h : ℝ≥0∞) (l b : Pl → ℝ≥0∞) : ∃ σ, forgiven h l b = h * (l σ - b σ) := by
  obtain ⟨σ, hσ⟩ := Finite.exists_min fun σ => l σ - b σ
  exact ⟨σ, by rw [forgiven]; congr 1; exact le_antisymm (iInf_le _ σ) (le_iInf hσ)⟩

/-- **When the critic is optimistic.** It claims at most `L` exactly if some plan has a bonus that covers its loss up to `r L`. -/
theorem forgiven_le_iff [Nonempty Pl] {h r : ℝ≥0∞} (hh : h * r = 1) (l b : Pl → ℝ≥0∞) (L : ℝ≥0∞) : forgiven h l b ≤ L ↔ ∃ σ, l σ ≤ r * L + b σ := by
  have h0 : r ≠ 0 := fun h' => by simp [h'] at hh
  have ht : r ≠ ∞ := fun h' => by
    by_cases hz : h = 0
    · simp [hz] at hh
    · simp [h', ENNReal.mul_top hz] at hh
  have key : ∀ σ, h * (l σ - b σ) ≤ L ↔ l σ ≤ r * L + b σ := fun σ => by
    rw [← tsub_le_iff_right, ← ENNReal.mul_le_mul_iff_right h0 ht, ← mul_assoc, mul_comm r h, hh, one_mul]
  constructor
  · intro hL
    obtain ⟨σ, hσ⟩ := forgiven_plan h l b
    exact ⟨σ, (key σ).1 (hσ ▸ hL)⟩
  · rintro ⟨σ, hσ⟩
    exact (mul_le_mul_right (iInf_le _ σ) _).trans ((key σ).2 hσ)

/-- **A rate and a comparison with every agent, in one bound.** The critic is `forgiven` for the horizon `2 ^ k`, `2 ^ k ≤ N ≤ 2 ^ (k + 1)`, and `S` its plan. Where it claims more than the least loss the excess is `B`. -/
theorem bonus_loss [Nonempty Pl] {C : ℝ≥0∞} (hC : C ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ C) (hq : ∀ H, ∑ σ, q H σ = 1) (hw : ∀ H, ∑ i, w H i = 1) {κ : ℝ≥0∞} (hκ : κ ≠ 0) (hκ' : κ ≠ ∞)
    {N k : ℕ} (h1 : 2 ^ k ≤ N) (h2 : N ≤ 2 * 2 ^ k) (β : Hist J Y → Pl → ℝ≥0∞) {x B : Hist J Y → ℝ≥0∞}
    (plan : ∀ H, mass G μ H ≠ 0 → ∀ σ, spend G (G.belief μ H) (S H) - β H (S H) ≤ spend G (G.belief μ H) σ - β H σ)
    (share : ∀ H, mass G μ H ≠ 0 → κ * ∑ σ, q H σ * spend G (G.belief μ H) σ ≤ q H (S H) * spend G (G.belief μ H) (S H) + x H)
    (claim : ∀ H, mass G μ H ≠ 0 → forgiven ((2 ^ k : ℕ) : ℝ≥0∞) (spend G (G.belief μ H)) (β H) ≤ least G Set.univ (1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) (G.belief μ H) + B H) :
    ∫⁻ θ, G.loss q (fun _ σ => σ) N [] θ ∂μ ≤ κ⁻¹ * (4 * ∫⁻ θ, G.loss w s N [] θ ∂μ +
      toll G μ q S (fun H => ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹ * B H + β H (S H)) N + bill G μ q (fun _ σ => σ) (fun H _ => x H) N) := by
  set h : ℝ≥0∞ := ((2 ^ k : ℕ) : ℝ≥0∞) with hh
  have hz : h ≠ 0 := by simp [hh]
  have ht : h ≠ ∞ := ENNReal.natCast_ne_top _
  have hi : h⁻¹ * h = 1 := ENNReal.inv_mul_cancel hz ht
  have hr : (1 - h⁻¹) + h⁻¹ = 1 := tsub_add_cancel_of_le (ENNReal.inv_le_one.2 (by rw [hh]; exact_mod_cast Nat.one_le_two_pow))
  have h3 := own_loss (G := G) (μ := μ) (S := S) (V := fun H => forgiven h (spend G (G.belief μ H)) (β H)) hq (F := least G Set.univ (1 - h⁻¹)) (fun ν _ σ => least_info ν σ) (r := h⁻¹) (ρ := 1)
    (β := fun H => β H (S H)) (B := B) share (fun H h0 => by
      show _ ≤ h⁻¹ * forgiven h (spend G (G.belief μ H)) (β H) + _
      rw [forgiven, ← mul_assoc, hi, one_mul]; exact le_tsub_add.trans (add_le_add (le_iInf (plan H h0)) le_rfl)) (fun H h0 => by rw [one_mul]; exact claim H h0) N
  obtain ⟨g, hg⟩ := exists_plain (G := G) (μ := μ) (s := s) hw N
  have h4 := least_le hC hc hr (ENNReal.inv_ne_zero.2 ht) μ (half_pow (by positivity) h1) g
  have h5 : (N : ℝ≥0∞) * h⁻¹ ≤ 2 := by rw [← div_eq_mul_inv]; exact ENNReal.div_le_of_le_mul (by rw [hh]; exact_mod_cast h2)
  calc _ = κ⁻¹ * (κ * ∫⁻ θ, G.loss q (fun _ σ => σ) N [] θ ∂μ) := by rw [← mul_assoc, ENNReal.inv_mul_cancel hκ hκ', one_mul]
    _ ≤ _ := by
      refine mul_le_mul_right (h3.trans (add_le_add (add_le_add ?_ le_rfl) le_rfl)) _
      rw [mul_one]
      calc _ ≤ 2 * (2 * ∫⁻ θ, G.loss w s N [] θ ∂μ) := mul_le_mul' h5 (h4.trans (mul_le_mul_right hg 2))
        _ = _ := by ring

end Own

/-! ### What a critic without error is, and how it changes with the horizon -/

section Verify
variable {Θ J Y Pl : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype Pl]
variable {G : World Θ J Y Pl} {μ : Measure Θ} [IsProbabilityMeasure μ] {S : Hist J Y → Pl} {V : Hist J Y → ℝ≥0∞} {γ r c : ℝ≥0∞}

lemma history_tower {H : Hist J Y} (h0 : mass G μ H ≠ 0) (σ : Pl) {f g : (J → Option Y) → Θ → ℝ≥0∞} (mf : ∀ o, Measurable (f o)) (mg : ∀ o, Measurable (g o))
    (h : ∀ o, mass G μ (H ++ [o]) ≠ 0 → ∫⁻ θ, f o θ ∂G.belief μ (H ++ [o]) ≤ ∫⁻ θ, g o θ ∂G.belief μ (H ++ [o])) :
    ∫⁻ θ, ∫⁻ u, f ((G.tree σ).seen u) θ ∂G.draw θ ∂G.belief μ H ≤ ∫⁻ θ, ∫⁻ u, g ((G.tree σ).seen u) θ ∂G.draw θ ∂G.belief μ H := by
  have := belief_prob h0
  refine tower (G := G) (G.belief μ H) σ mf mg fun o ho => ?_
  rw [belief_append μ h0]
  refine h o fun hz => ho ?_
  rw [mass, belief_lintegral _ (meas_like _), mul_eq_zero.2 (Or.inr ?_)]
  rw [← hz, mass]; exact lintegral_congr fun θ => by simp [World.like]

/-- If `V` never claims more than the next loss and what follows, it claims no more than the loss of any plan of action. -/
theorem claim_least (hc : c ≠ ∞) (hV : ∀ H, V H ≤ c) (hr : γ + r = 1) (hz : r ≠ 0)
    (bell : ∀ H, mass G μ H ≠ 0 → ∀ σ, V H ≤ spend G (G.belief μ H) σ + γ * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H) : V [] ≤ least G Set.univ γ μ := by
  refine le_iInf₂ fun g _ => ?_
  have hγ : γ < 1 := by
    rw [← hr]; exact ENNReal.lt_add_right (le_self_add.trans_lt (hr.trans_lt ENNReal.one_lt_top)).ne hz
  have key : ∀ n H, mass G μ H ≠ 0 → V H ≤ ∫⁻ θ, faded G γ g n H θ ∂G.belief μ H + γ ^ n * c := fun n => by
    induction n with
    | zero => intro H _; simpa [faded] using hV H
    | succ n ih =>
      intro H h0
      have hP := belief_prob h0
      refine (bell H h0 (g H)).trans ?_
      have h1 := history_tower h0 (g H) (f := fun o _ => V (H ++ [o])) (g := fun o θ => faded G γ g n (H ++ [o]) θ + γ ^ n * c) (fun _ => measurable_const) (fun _ => (meas_faded g n _).add measurable_const) fun o ho => by
        have := belief_prob ho
        rw [lintegral_const, measure_univ, mul_one, lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]; exact ih _ ho
      have h2 : ∫⁻ θ, ∫⁻ u, (faded G γ g n (H ++ [(G.tree (g H)).seen u]) θ + γ ^ n * c) ∂G.draw θ ∂G.belief μ H = ∫⁻ θ, ∫⁻ u, faded G γ g n (H ++ [(G.tree (g H)).seen u]) θ ∂G.draw θ ∂G.belief μ H + γ ^ n * c := by
        simp only [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]
      rw [h2] at h1
      simp only [faded]
      rw [lintegral_add_left (G.cost_meas _), lintegral_const_mul _ (meas_draw fun u => meas_faded g n _)]
      calc _ ≤ spend G (G.belief μ H) (g H) + γ * _ := add_le_add le_rfl (mul_le_mul_right h1 _)
        _ = _ := by rw [spend, mul_add, pow_succ']; ring
  have h3 : Tendsto (fun n => ∫⁻ θ, ever G γ g θ ∂μ + γ ^ n * c) atTop (𝓝 (∫⁻ θ, ever G γ g θ ∂μ + 0 * c)) :=
    tendsto_const_nhds.add (ENNReal.Tendsto.mul_const (ENNReal.tendsto_pow_atTop_nhds_zero_of_lt_one hγ) (Or.inr hc))
  rw [zero_mul, add_zero] at h3
  refine ge_of_tendsto' h3 fun n => ?_
  have := key n [] (by rw [mass_nil]; exact one_ne_zero)
  rw [belief_nil] at this
  exact this.trans (add_le_add (lintegral_mono fun θ => le_iSup (fun n => faded G γ g n [] θ) n) le_rfl)

/-- If the plans `S` pay for themselves, `V` claims at least the least loss. -/
theorem least_claim (fall : ∀ H, mass G μ H ≠ 0 → spend G (G.belief μ H) (S H) + γ * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree (S H)).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H) : least G Set.univ γ μ ≤ V [] := by
  have key : ∀ n H, mass G μ H ≠ 0 → ∫⁻ θ, faded G γ S n H θ ∂G.belief μ H ≤ V H := fun n => by
    induction n with
    | zero => intro H _; simp [faded]
    | succ n ih =>
      intro H h0
      have hP := belief_prob h0
      refine le_trans ?_ (fall H h0)
      simp only [faded]
      rw [lintegral_add_left (G.cost_meas _), lintegral_const_mul _ (meas_draw fun u => meas_faded S n _)]
      refine add_le_add le_rfl (mul_le_mul_right ?_ _)
      exact history_tower h0 (S H) (f := fun o θ => faded G γ S n (H ++ [o]) θ) (g := fun o _ => V (H ++ [o])) (fun _ => meas_faded S n _) (fun _ => measurable_const) fun o ho => by
        have := belief_prob ho
        rw [lintegral_const, measure_univ, mul_one]; exact ih _ ho
  refine (iInf₂_le S (Set.mem_univ _)).trans ?_
  unfold ever
  rw [lintegral_iSup (fun n => meas_faded S n _) (monotone_nat_of_le_succ fun n θ => faded_mono S θ n [])]
  refine iSup_le fun n => ?_
  have := key n [] (by rw [mass_nil]; exact one_ne_zero)
  rwa [belief_nil] at this

/-- What can come up after a history that can come up can come up from the start. -/
lemma mass_append {H₀ : Hist J Y} (h : mass G μ H₀ ≠ 0) {K : Hist J Y} (hK : mass G (G.belief μ H₀) K ≠ 0) : mass G μ (H₀ ++ K) ≠ 0 := fun hz => hK (by
  rw [mass, belief_lintegral _ (meas_like _), mul_eq_zero.2 (Or.inr ?_)]
  rw [← hz, mass]; exact lintegral_congr fun θ => by simp [World.like])

/-- **A critic without error is the least loss.** So what a critic has to read is whatever the least loss depends on, and nothing else is needed. -/
theorem critic_exact (hc : c ≠ ∞) (hV : ∀ H, V H ≤ c) (hr : γ + r = 1) (hz : r ≠ 0)
    (fall : ∀ H, mass G μ H ≠ 0 → spend G (G.belief μ H) (S H) + γ * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree (S H)).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H)
    (bell : ∀ H, mass G μ H ≠ 0 → ∀ σ, V H ≤ spend G (G.belief μ H) σ + γ * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H) (H : Hist J Y) (h0 : mass G μ H ≠ 0) :
    V H = least G Set.univ γ (G.belief μ H) := by
  have hP := belief_prob h0
  have e1 : V H = (fun K => V (H ++ K)) [] := by simp
  rw [e1]
  refine le_antisymm (claim_least hc (fun K => hV _) hr hz fun K hK σ => ?_) (least_claim (G := G) (μ := G.belief μ H) (γ := γ) (V := fun K => V (H ++ K)) (S := fun K => S (H ++ K)) fun K hK => ?_)
  · have := bell (H ++ K) (mass_append h0 hK) σ
    simpa only [belief_append μ h0, List.append_assoc] using this
  · have := fall (H ++ K) (mass_append h0 hK)
    simpa only [belief_append μ h0, List.append_assoc] using this

lemma faded_gamma {γ' : ℝ≥0∞} (h : γ ≤ γ') (g : Hist J Y → Pl) (θ : Θ) : ∀ n H, faded G γ g n H θ ≤ faded G γ' g n H θ
  | 0, _ => le_rfl
  | n + 1, _ => add_le_add le_rfl (mul_le_mul' h (lintegral_mono fun _ => faded_gamma h g θ n _))

/-- A longer horizon has more to lose. -/
lemma least_mono {γ' : ℝ≥0∞} (h : γ ≤ γ') : least G Set.univ γ μ ≤ least G Set.univ γ' μ :=
  iInf₂_mono fun g _ => lintegral_mono fun θ => iSup_mono fun n => faded_gamma h g θ n []

/-- **How the critics of two horizons compare.** The least loss for a horizon that is `r / r'` times as long is at most `r / r'` times as large. So a critic for each doubling is within 2 of the critic for every
horizon between, and the bonus that a plan needs to look good, its loss less `r` times the least loss, never falls when the horizon grows. -/
theorem scale [Nonempty Pl] {γ' r' : ℝ≥0∞} (hr : γ + r = 1) (hr' : γ' + r' = 1) (h0 : r' ≠ 0) (h : r' ≤ r) : r' * least G Set.univ γ' μ ≤ r * least G Set.univ γ μ := by
  have ht : r' ≠ ∞ := (le_add_self.trans_lt (hr'.trans_lt ENNReal.one_lt_top)).ne
  have hrt : r ≠ ∞ := (le_add_self.trans_lt (hr.trans_lt ENNReal.one_lt_top)).ne
  set ρ := r / r' with hρ
  have h1 : 1 ≤ ρ := by rw [hρ, ENNReal.le_div_iff_mul_le (Or.inl h0) (Or.inl ht), one_mul]; exact h
  have hρt : ρ ≠ ∞ := ENNReal.div_ne_top hrt h0
  have hρr : ρ * r' = r := ENNReal.div_mul_cancel h0 ht
  have hγt : γ ≠ ∞ := (le_self_add.trans_lt (hr.trans_lt ENNReal.one_lt_top)).ne
  -- `ρ γ' = γ + (ρ - 1)`
  have h2 : ρ * γ' + 1 = γ + ρ := by
    have a1 : ρ * γ' + r = ρ := by rw [← hρr, ← mul_add, hr', mul_one]
    have : ρ * γ' + 1 + r = γ + ρ + r := by
      calc _ = (ρ * γ' + r) + 1 := by ring
        _ = ρ + (γ + r) := by rw [a1, hr]
        _ = _ := by ring
    exact (ENNReal.add_left_inj hrt).1 this
  have st : ∀ H : Hist J Y, ∃ σ, mass G μ H ≠ 0 → spend G (G.belief μ H) σ + γ * after G (least G Set.univ γ) (G.belief μ H) σ ≤ least G Set.univ γ (G.belief μ H) := fun H => by
    by_cases h : mass G μ H = 0
    · exact ⟨Classical.arbitrary _, fun h' => absurd h h'⟩
    · have := belief_prob h
      obtain ⟨σ, hσ⟩ := least_step (G := G) (𝒢 := Set.univ) (fun _ _ _ => Set.mem_univ _) γ (G.belief μ H)
      exact ⟨σ, fun _ => hσ⟩
  choose S hS using st
  have h3 : least G Set.univ γ' μ ≤ ρ * least G Set.univ γ μ := by
    have := least_claim (G := G) (μ := μ) (S := S) (γ := γ') (V := fun H => ρ * least G Set.univ γ (G.belief μ H)) fun H hH => by
      have hP := belief_prob hH
      have e : ∫⁻ θ, ∫⁻ u, ρ * least G Set.univ γ (G.belief μ (H ++ [(G.tree (S H)).seen u])) ∂G.draw θ ∂G.belief μ H = ρ * after G (least G Set.univ γ) (G.belief μ H) (S H) := by
        unfold after; simp only [belief_append μ hH]
        rw [← lintegral_const_mul _ (meas_draw (G := G) (f := fun u _ => least G Set.univ γ (G.belief μ (H ++ [(G.tree (S H)).seen u]))) fun _ => measurable_const)]
        exact lintegral_congr fun θ => lintegral_const_mul _ Measurable.of_discrete
      rw [e]
      set A := after G (least G Set.univ γ) (G.belief μ H) (S H)
      set L := least G Set.univ γ (G.belief μ H)
      set p := spend G (G.belief μ H) (S H)
      have hA : A ≤ L := least_info _ _
      have hL := hS H hH
      by_cases hAt : A = ∞
      · have hLt : L = ∞ := top_le_iff.1 (hAt ▸ hA)
        rw [hLt, ENNReal.mul_top (by exact (zero_lt_one.trans_le h1).ne')]; exact le_top
      obtain ⟨z, hz⟩ := le_iff_exists_add.1 h1
      have hz' : ρ * γ' = γ + z := by
        have : ρ * γ' + 1 = (γ + z) + 1 := by rw [h2, hz]; ring
        exact (ENNReal.add_left_inj ENNReal.one_ne_top).1 this
      calc p + γ' * (ρ * A) = (p + γ * A) + z * A := by rw [← mul_assoc, mul_comm γ' ρ, hz']; ring
        _ ≤ L + z * L := add_le_add hL (mul_le_mul_right hA _)
        _ = ρ * L := by rw [hz]; ring
    simpa [belief_nil] using this
  calc _ ≤ r' * (ρ * least G Set.univ γ μ) := mul_le_mul_right h3 _
    _ = _ := by rw [← mul_assoc, mul_comm r' ρ, hρr]
end Verify

/-! ### Rows of bits -/

section Rows
variable {R C : Type} [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C]

/-- Sum of the bits of row `i`. -/
def par (θ : R × C → Bool) (i : R) : ZMod 2 := ∑ j, if θ (i, j) then 1 else 0

variable (R C) in
/-- Dig cell `p`, at cost `c`, and see its bit. Or bet that the bits of row `i` add up to `b`. A wrong bet costs 1. A bet shows nothing. Any row will do. -/
noncomputable def rows (c : ℝ≥0∞) : World (R × C → Bool) (Option (R × C)) Bool ((R × C) ⊕ (R × ZMod 2)) :=
  tries (fun j => Kernel.deterministic (fun θ : R × C → Bool => match j with | some p => θ p | none => false) (measurable_of_countable _)) (fun σ => match σ with | .inl p => some p | .inr _ => none)
    (fun σ θ => match σ with | .inl _ => c | .inr (i, b) => if par θ i = b then 0 else 1) fun _ => measurable_of_countable _

variable (R C) in
/-- All worlds are equally likely. -/
noncomputable def even : Measure (R × C → Bool) := (Fintype.card (R × C → Bool) : ℝ≥0∞)⁻¹ • Measure.count

instance : IsProbabilityMeasure (even R C) := ⟨by
  rw [even, Measure.smul_apply, Measure.count_univ, smul_eq_mul, ENat.card_eq_coe_fintype_card]
  exact ENNReal.inv_mul_cancel (by simp) (by simp)⟩

/-- Turn over the bit of cell `p`. -/
def flip (p : R × C) (θ : R × C → Bool) : R × C → Bool := Function.update θ p (!θ p)

lemma flip_flip (p : R × C) (θ : R × C → Bool) : flip p (flip p θ) = θ := by simp [flip]

lemma even_flip (p : R × C) (f : (R × C → Bool) → ℝ≥0∞) : ∫⁻ θ, f (flip p θ) ∂even R C = ∫⁻ θ, f θ ∂even R C := by
  simp only [even, lintegral_smul_measure, lintegral_count, tsum_fintype]
  congr 1
  exact Equiv.sum_comp ⟨flip p, flip p, flip_flip p, flip_flip p⟩ f

lemma par_flip (i : R) (j : C) (θ : R × C → Bool) : par (flip (i, j) θ) i = par θ i + 1 := by
  unfold par
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j), ← Finset.add_sum_erase _ (fun j => if θ (i, j) then (1 : ZMod 2) else 0) (Finset.mem_univ j)]
  have h1 : ∀ k ∈ Finset.univ.erase j, (if flip (i, j) θ (i, k) then (1 : ZMod 2) else 0) = if θ (i, k) then 1 else 0 := fun k hk => by
    rw [flip, Function.update_of_ne (by simpa using Finset.ne_of_mem_erase hk)]
  rw [Finset.sum_congr rfl h1]
  have h2 : flip (i, j) θ (i, j) = !θ (i, j) := by simp [flip]
  rw [h2]
  have : ∀ x : Bool, ∀ s : ZMod 2, (if (!x) = true then (1 : ZMod 2) else 0) + s = (if x = true then 1 else 0) + s + 1 := by decide
  exact this _ _

/-- The cells dug so far. -/
noncomputable def dug (H : Hist (Option (R × C)) Bool) : Finset (R × C) := Finset.univ.filter fun p => ∃ o ∈ H, o (some p) ≠ none

/-- How many cells of row `i` are still to be dug. -/
noncomputable def left (H : Hist (Option (R × C)) Bool) (i : R) : ℕ := (Finset.univ.filter fun j => (i, j) ∉ dug H).card

/-- **The feature**: what is still to be dug in the row that is nearest to done. -/
noncomputable def nearest [Nonempty R] (H : Hist (Option (R × C)) Bool) : ℕ := Finset.univ.inf' Finset.univ_nonempty (left H)

lemma nearest_le [Nonempty R] (H : Hist (Option (R × C)) Bool) (i : R) : nearest H ≤ left H i := Finset.inf'_le _ (Finset.mem_univ i)
lemma exists_nearest [Nonempty R] (H : Hist (Option (R × C)) Bool) : ∃ i, nearest H = left H i := by
  obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_inf' (Finset.univ_nonempty (α := R)) (left H); exact ⟨i, hi⟩

variable {c : ℝ≥0∞}

lemma visit_rows (σ : (R × C) ⊕ (R × ZMod 2)) (u : Option (R × C) → Bool) : ((rows R C c).tree σ).visit u = {match σ with | .inl p => some p | .inr _ => none} := by
  rcases σ with _ | _ <;> rfl

lemma seen_rows (σ : (R × C) ⊕ (R × ZMod 2)) (u : Option (R × C) → Bool) (p : R × C) : ((rows R C c).tree σ).seen u (some p) ≠ none ↔ σ = .inl p := by
  rcases σ with p' | b
  · by_cases h : p = p'
    · subst h; simp [Tree.seen_mem (t := (rows R C c).tree (.inl p)) (u := u) (j := some p) (by rw [visit_rows]; simp)]
    · rw [Tree.seen_not (by rw [visit_rows]; simpa using h)]; simpa using Ne.symm h
  · rw [Tree.seen_not (by rw [visit_rows]; simp)]; simp

lemma dug_dig (H : Hist (Option (R × C)) Bool) (p : R × C) (u) : dug (H ++ [((rows R C c).tree (.inl p)).seen u]) = insert p (dug H) := by
  ext p'
  simp only [dug, Finset.mem_filter, Finset.mem_univ, true_and, List.mem_append, List.mem_singleton, Finset.mem_insert]
  constructor
  · rintro ⟨o, ho | rfl, h⟩
    · exact Or.inr ⟨o, ho, h⟩
    · exact Or.inl (Sum.inl.inj ((seen_rows _ _ _).1 h)).symm
  · rintro (rfl | ⟨o, ho, h⟩)
    · exact ⟨_, Or.inr rfl, (seen_rows _ _ _).2 rfl⟩
    · exact ⟨o, Or.inl ho, h⟩

lemma dug_bet (H : Hist (Option (R × C)) Bool) (b : R × ZMod 2) (u) : dug (H ++ [((rows R C c).tree (.inr b)).seen u]) = dug H := by
  ext p'
  simp only [dug, Finset.mem_filter, Finset.mem_univ, true_and, List.mem_append, List.mem_singleton]
  constructor
  · rintro ⟨o, ho | rfl, h⟩
    · exact ⟨o, ho, h⟩
    · exact absurd ((seen_rows _ _ _).1 h) (by simp)
  · rintro ⟨o, ho, h⟩; exact ⟨o, Or.inl ho, h⟩

lemma left_dig (H : Hist (Option (R × C)) Bool) (p : R × C) (u) (i : R) : left H i ≤ left (H ++ [((rows R C c).tree (.inl p)).seen u]) i + 1 ∧
    (i = p.1 → p ∉ dug H → left (H ++ [((rows R C c).tree (.inl p)).seen u]) i + 1 ≤ left H i) := by
  have e : (Finset.univ.filter fun j => (i, j) ∉ dug (H ++ [((rows R C c).tree (.inl p)).seen u])) = (Finset.univ.filter fun j => (i, j) ∉ dug H).filter fun j => (i, j) ≠ p := by
    ext j; rw [dug_dig]; simp [not_or, and_comm]
  unfold left
  rw [e]
  constructor
  · have : (Finset.univ.filter fun j => (i, j) ∉ dug H) ⊆ insert p.2 ((Finset.univ.filter fun j => (i, j) ∉ dug H).filter fun j => (i, j) ≠ p) := fun j hj => by
      by_cases h : (i, j) = p
      · rw [← h]; exact Finset.mem_insert_self _ _
      · exact Finset.mem_insert_of_mem (Finset.mem_filter.2 ⟨hj, h⟩)
    exact (Finset.card_le_card this).trans (Finset.card_insert_le _ _)
  · intro hi hp
    refine Finset.card_lt_card (Finset.filter_ssubset.2 ⟨p.2, ?_, ?_⟩)
    · simpa [hi] using hp
    · simp [hi]

lemma left_bet (H : Hist (Option (R × C)) Bool) (b : R × ZMod 2) (u) : left (H ++ [((rows R C c).tree (.inr b)).seen u]) = left H := by
  funext i; unfold left; rw [dug_bet]

lemma nearest_bet [Nonempty R] (H : Hist (Option (R × C)) Bool) (b : R × ZMod 2) (u) : nearest (H ++ [((rows R C c).tree (.inr b)).seen u]) = nearest H := by
  unfold nearest; rw [left_bet]

lemma nearest_dig [Nonempty R] (H : Hist (Option (R × C)) Bool) (p : R × C) (u) : nearest H ≤ nearest (H ++ [((rows R C c).tree (.inl p)).seen u]) + 1 := by
  obtain ⟨i, hi⟩ := exists_nearest (H ++ [((rows R C c).tree (.inl p)).seen u])
  rw [hi]; exact (nearest_le H i).trans (left_dig H p u i).1

/-! What a history says about the worlds. -/

lemma lik_rows (j : Option (R × C)) (θ : R × C → Bool) (y : Bool) : (rows R C c).lik j θ {y} = if (match j with | some p => θ p | none => false) = y then 1 else 0 := by
  have h : (rows R C c).lik j θ = Measure.dirac (match j with | some p => θ p | none => false) := Kernel.deterministic_apply (measurable_of_countable _) θ
  rw [h, Measure.dirac_apply]; simp [Set.indicator]

lemma like_flip (H : Hist (Option (R × C)) Bool) {p : R × C} (hp : p ∉ dug H) (θ : R × C → Bool) : (rows R C c).like H (flip p θ) = (rows R C c).like H θ := by
  unfold World.like
  congr 1
  refine List.map_congr_left fun o ho => Finset.prod_congr rfl fun j _ => ?_
  rcases hj : o j with _ | y
  · simp only [Option.elim]
  simp only [Option.elim, lik_rows]
  rcases j with _ | p'
  · simp only
  have hne : p' ≠ p := by
    rintro rfl; exact hp (Finset.mem_filter.2 ⟨Finset.mem_univ _, o, ho, by simp [hj]⟩)
  have hf : flip p θ p' = θ p' := Function.update_of_ne hne _ _
  simp only [hf]

lemma like_seen {H : Hist (Option (R × C)) Bool} {θ : R × C → Bool} (h : (rows R C c).like H θ ≠ 0) {o} (ho : o ∈ H) {p : R × C} {y : Bool} (hy : o (some p) = some y) : θ p = y := by
  have h1 : (∏ j, (o j).elim 1 fun y => (rows R C c).lik j θ {y}) ≠ 0 := fun hz => h (List.prod_eq_zero (List.mem_map.2 ⟨o, ho, hz⟩))
  have h2 := Finset.prod_ne_zero_iff.1 h1 (some p) (Finset.mem_univ _)
  rw [hy] at h2
  simp only [Option.elim, lik_rows] at h2
  by_contra hn; exact h2 (if_neg hn)

lemma cost_bet (i : R) (b : ZMod 2) (θ : R × C → Bool) : (rows R C c).cost (.inr (i, b)) θ = if par θ i = b then 0 else 1 := rfl

/-- While a cell of the row is hidden, a bet on it is a coin toss. -/
lemma spend_hidden {H : Hist (Option (R × C)) Bool} (h0 : mass (rows R C c) (even R C) H ≠ 0) {i : R} (hi : left H i ≠ 0) (b : ZMod 2) :
    spend (rows R C c) ((rows R C c).belief (even R C) H) (.inr (i, b)) = 2⁻¹ := by
  obtain ⟨j, hj⟩ := Finset.card_pos.1 (Nat.pos_of_ne_zero hi)
  have hj : (i, j) ∉ dug H := (Finset.mem_filter.1 hj).2
  have hP := belief_prob h0
  set K := (rows R C c).cost (.inr (i, b)) with hK
  have h1 : ∀ θ, K θ + K (flip (i, j) θ) = 1 := fun θ => by
    simp only [hK, cost_bet, par_flip]
    have : ∀ x b : ZMod 2, (x = b ∧ x + 1 ≠ b) ∨ (x ≠ b ∧ x + 1 = b) := by decide
    rcases this (par θ i) b with ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp [h, h']
  have mK : Measurable K := (rows R C c).cost_meas _
  have h2 : ∫⁻ θ, K (flip (i, j) θ) ∂(rows R C c).belief (even R C) H = ∫⁻ θ, K θ ∂(rows R C c).belief (even R C) H := by
    rw [belief_lintegral _ mK, belief_lintegral _ (measurable_of_countable _), ← even_flip (i, j) fun θ => (rows R C c).like H θ * K θ]
    simp only [like_flip H hj]
  have h3 : 2 * ∫⁻ θ, K θ ∂(rows R C c).belief (even R C) H = 1 := by
    rw [two_mul]; nth_rewrite 2 [← h2]
    rw [← lintegral_add_left mK]; simp [h1]
  exact ENNReal.eq_inv_of_mul_eq_one_left (by rw [mul_comm]; exact h3)

/-- When a row is dug through, some bet on it is sure. -/
lemma spend_done {H : Hist (Option (R × C)) Bool} (h0 : mass (rows R C c) (even R C) H ≠ 0) {i : R} (hi : left H i = 0) :
    ∃ b, spend (rows R C c) ((rows R C c).belief (even R C) H) (.inr (i, b)) = 0 := by
  have h1 : ∃ θ₀, (rows R C c).like H θ₀ ≠ 0 := by
    by_contra hn; push Not at hn; exact h0 (by simp [mass, hn])
  obtain ⟨θ₀, hθ₀⟩ := h1
  refine ⟨par θ₀ i, ?_⟩
  rw [spend, belief_lintegral _ ((rows R C c).cost_meas _)]
  have : ∀ θ, (rows R C c).like H θ * (rows R C c).cost (.inr (i, par θ₀ i)) θ = 0 := fun θ => by
    by_cases hθ : (rows R C c).like H θ = 0
    · rw [hθ, zero_mul]
    have : par θ i = par θ₀ i := Finset.sum_congr rfl fun j _ => by
      have hj : (i, j) ∈ dug H := by
        by_contra hn
        exact (Finset.card_pos.2 ⟨j, Finset.mem_filter.2 ⟨Finset.mem_univ _, hn⟩⟩).ne' hi
      obtain ⟨o, ho, hn⟩ := (Finset.mem_filter.1 hj).2
      obtain ⟨y, hy⟩ := Option.ne_none_iff_exists'.1 hn
      rw [like_seen hθ ho hy, like_seen hθ₀ ho hy]
    rw [cost_bet, if_pos this, mul_zero]
  simp [this]

lemma spend_dig {ν : Measure (R × C → Bool)} [IsProbabilityMeasure ν] (p : R × C) : spend (rows R C c) ν (.inl p) = c := by
  have : (rows R C c).cost (.inl p) = fun _ => c := rfl
  rw [spend, this, lintegral_const, measure_univ, mul_one]

/-- The least loss when `n` cells are to be dug: dig them, or bet for ever. `h` is the horizon. -/
noncomputable def due' (c γ h : ℝ≥0∞) : ℕ → ℝ≥0∞
  | 0 => 0
  | n + 1 => min (2⁻¹ * h) (c + γ * due' c γ h n)

variable {γ r h : ℝ≥0∞}

lemma due_le (n : ℕ) : due' c γ h n ≤ 2⁻¹ * h := by cases n with | zero => exact zero_le | succ n => exact min_le_left _ _

lemma due_step (n : ℕ) : due' c γ h n ≤ due' c γ h (n + 1) := by
  induction n with
  | zero => exact zero_le
  | succ n ih => exact min_le_min le_rfl (add_le_add le_rfl (mul_le_mul_right ih _))

lemma due_mono' {m n : ℕ} (hmn : m ≤ n) : due' c γ h m ≤ due' c γ h n := monotone_nat_of_le_succ (fun n => due_step n) hmn

lemma due_cost (hγ : γ ≤ 1) (n : ℕ) : due' c γ h n ≤ n * c := by
  induction n with
  | zero => exact zero_le
  | succ n ih =>
    calc _ ≤ c + γ * due' c γ h n := min_le_right _ _
      _ ≤ c + n * c := add_le_add le_rfl ((mul_le_of_le_one_left zero_le hγ).trans ih)
      _ = _ := by push_cast; ring

/-- **The feature is enough.** The critic that reads only what is still to be dug in the nearest row meets the conditions of `critic_ratio` with no error at all, however many rows there are. -/
theorem rows_critic [Nonempty R] (hr : γ + r = 1) (hh : h * r = 1) : ∃ S : Hist (Option (R × C)) Bool → (R × C) ⊕ (R × ZMod 2), ∀ H, mass (rows R C c) (even R C) H ≠ 0 →
    spend (rows R C c) ((rows R C c).belief (even R C) H) (S H) + γ * ∫⁻ θ, ∫⁻ u, due' c γ h (nearest (H ++ [((rows R C c).tree (S H)).seen u])) ∂(rows R C c).draw θ ∂(rows R C c).belief (even R C) H ≤ due' c γ h (nearest H) ∧
    (∀ σ, ∫⁻ θ, ∫⁻ u, due' c γ h (nearest (H ++ [((rows R C c).tree σ).seen u])) ∂(rows R C c).draw θ ∂(rows R C c).belief (even R C) H ≤ due' c γ h (nearest H)) ∧
    ∀ σ, due' c γ h (nearest H) ≤ spend (rows R C c) ((rows R C c).belief (even R C) H) σ + γ * ∫⁻ θ, ∫⁻ u, due' c γ h (nearest (H ++ [((rows R C c).tree σ).seen u])) ∂(rows R C c).draw θ ∂(rows R C c).belief (even R C) H := by
  have key : ∀ H, mass (rows R C c) (even R C) H ≠ 0 → ∃ σ, spend (rows R C c) ((rows R C c).belief (even R C) H) σ + γ * ∫⁻ θ, ∫⁻ u, due' c γ h (nearest (H ++ [((rows R C c).tree σ).seen u])) ∂(rows R C c).draw θ ∂(rows R C c).belief (even R C) H ≤ due' c γ h (nearest H) := fun H h0 => by
    have hP := belief_prob h0
    obtain ⟨i, hi⟩ := exists_nearest H
    rcases hn : nearest H with _ | n
    · obtain ⟨b, hb⟩ := spend_done h0 (hi ▸ hn)
      refine ⟨.inr (i, b), ?_⟩
      simp only [nearest_bet, hn, hb]
      simp [due']
    · rw [due']
      rcases le_total (2⁻¹ * h) (c + γ * due' c γ h n) with hm | hm
      · refine ⟨.inr (i, 0), ?_⟩
        rw [min_eq_left hm, spend_hidden h0 (by omega)]
        simp only [nearest_bet, lintegral_const, measure_univ, mul_one]
        calc _ ≤ 2⁻¹ * (h * r) + γ * (2⁻¹ * h) := by rw [hh, mul_one]; exact add_le_add le_rfl (mul_le_mul_right (due_le _) _)
          _ = 2⁻¹ * h * (γ + r) := by ring
          _ = _ := by rw [hr, mul_one]
      · obtain ⟨j, hj⟩ := Finset.card_pos.1 (Nat.pos_of_ne_zero (show left H i ≠ 0 by omega))
        have hj : (i, j) ∉ dug H := (Finset.mem_filter.1 hj).2
        refine ⟨.inl (i, j), ?_⟩
        rw [min_eq_right hm, spend_dig]
        refine add_le_add le_rfl (mul_le_mul_right ?_ _)
        refine (lintegral_mono fun θ => lintegral_mono fun u => due_mono' (n := n) ?_).trans (by simp)
        have h1 := (left_dig (c := c) H (i, j) u i).2 rfl hj
        have h2 := nearest_le (H ++ [((rows R C c).tree (.inl (i, j))).seen u]) i
        omega
  have ex : ∀ H, ∃ σ, mass (rows R C c) (even R C) H ≠ 0 → spend (rows R C c) ((rows R C c).belief (even R C) H) σ + γ * ∫⁻ θ, ∫⁻ u, due' c γ h (nearest (H ++ [((rows R C c).tree σ).seen u])) ∂(rows R C c).draw θ ∂(rows R C c).belief (even R C) H ≤ due' c γ h (nearest H) := fun H => by
    by_cases h0 : mass (rows R C c) (even R C) H = 0
    · exact ⟨.inr (Classical.arbitrary R, 0), fun h => absurd h0 h⟩
    · obtain ⟨σ, hσ⟩ := key H h0; exact ⟨σ, fun _ => hσ⟩
  choose S hS using ex
  refine ⟨S, fun H h0 => ⟨hS H h0, fun σ => ?_, fun σ => ?_⟩⟩ <;> have hP := belief_prob h0
  · refine (lintegral_mono fun θ => lintegral_mono fun u => due_mono' (n := nearest H) ?_).trans (by simp)
    rcases σ with p | b
    · refine Finset.le_inf' _ _ fun i _ => (nearest_le _ i).trans ?_
      unfold left; rw [dug_dig]
      exact Finset.card_le_card fun j hj => by simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, not_or] at hj ⊢; exact hj.2
    · rw [nearest_bet]
  · rcases σ with p | ⟨i, b⟩
    · rw [spend_dig]
      rcases hn : nearest H with _ | n
      · exact zero_le
      · refine (min_le_right _ _).trans (add_le_add le_rfl (mul_le_mul_right ?_ _))
        calc due' c γ h n = ∫⁻ θ, ∫⁻ _, due' c γ h n ∂(rows R C c).draw θ ∂(rows R C c).belief (even R C) H := by simp
          _ ≤ _ := lintegral_mono fun θ => lintegral_mono fun u => due_mono' (by have := nearest_dig (c := c) H p u; omega)
    · simp only [nearest_bet, lintegral_const, measure_univ, mul_one]
      by_cases hz : nearest H = 0
      · rw [hz]; exact zero_le
      rw [spend_hidden h0 (by have := nearest_le H i; omega)]
      calc due' c γ h (nearest H) = r * due' c γ h (nearest H) + γ * due' c γ h (nearest H) := by rw [← add_mul, add_comm r, hr, one_mul]
        _ ≤ r * (2⁻¹ * h) + γ * due' c γ h (nearest H) := add_le_add (mul_le_mul_right (due_le _) _) le_rfl
        _ = 2⁻¹ * (h * r) + γ * due' c γ h (nearest H) := by ring
        _ = _ := by rw [hh, mul_one]

/-- So it is the least loss. -/
theorem rows_least [Nonempty R] (hr : γ + r = 1) (hh : h * r = 1) {H : Hist (Option (R × C)) Bool} (h0 : mass (rows R C c) (even R C) H ≠ 0) :
    due' c γ h (nearest H) = least (rows R C c) Set.univ γ ((rows R C c).belief (even R C) H) := by
  have hz : r ≠ 0 := fun h' => by simp [h'] at hh
  have ht : h ≠ ∞ := fun h' => by rw [h', ENNReal.top_mul hz] at hh; exact ENNReal.top_ne_one hh
  obtain ⟨S, hS⟩ := rows_critic (R := R) (C := C) (c := c) hr hh
  exact critic_exact (G := rows R C c) (μ := even R C) (V := fun H => due' c γ h (nearest H)) (S := S) (c := 2⁻¹ * h) (ENNReal.mul_ne_top (by simp) ht) (fun H => due_le _) hr hz (fun H h0 => (hS H h0).1) (fun H h0 => (hS H h0).2.2) H h0

/-! ### Two natural readings that fail -/

/-- The history in which the cells of `L` were dug and all showed `false`. -/
def blank (L : List (R × C)) : Hist (Option (R × C)) Bool := L.map fun p j => if j = some p then some false else none

lemma dug_blank (L : List (R × C)) : dug (blank L) = L.toFinset := by
  ext p; simp [dug, blank]; exact ⟨fun ⟨_, _, h, e⟩ => e ▸ h, fun h => ⟨p.1, p.2, h, rfl⟩⟩

lemma mass_blank (L : List (R × C)) : mass (rows R C c) (even R C) (blank L) ≠ 0 := by
  have h1 : (rows R C c).like (blank L) (fun _ => false) = 1 := by
    unfold World.like blank
    rw [List.map_map]
    refine List.prod_eq_one fun x hx => ?_
    obtain ⟨p, _, rfl⟩ := List.mem_map.1 hx
    refine Finset.prod_eq_one fun j _ => ?_
    by_cases hj : j = some p
    · subst hj; simp [lik_rows]
    · simp [hj]
  rw [mass, even, lintegral_smul_measure, lintegral_count, tsum_fintype]
  refine mul_ne_zero (by simp) fun hz => ?_
  have := Finset.sum_eq_zero_iff.1 hz (fun _ => false) (Finset.mem_univ _)
  rw [h1] at this; exact one_ne_zero this

/-- **The total doubt is not enough.** With `n + 1` rows of `n + 1` bits, dig one row through, or one cell in each row. As many bits are open after either, so the entropy of the belief is the same. The least loss is 0 after the one and `due' n` after the
other. A critic that gives both the same value is off by half of `due' n` after one of them. -/
theorem total_blind {n : ℕ} (hr : γ + r = 1) (hh : h * r = 1) : ∃ H₁ H₂ : Hist (Option (Fin (n + 1) × Fin (n + 1))) Bool, mass (rows _ _ c) (even _ _) H₁ ≠ 0 ∧ mass (rows _ _ c) (even _ _) H₂ ≠ 0 ∧
    (dug H₁).card = (dug H₂).card ∧ least (rows _ _ c) Set.univ γ ((rows _ _ c).belief (even _ _) H₁) = 0 ∧ least (rows _ _ c) Set.univ γ ((rows _ _ c).belief (even _ _) H₂) = due' c γ h n := by
  let L₁ : List (Fin (n + 1) × Fin (n + 1)) := (List.finRange (n + 1)).map fun j => (0, j)
  let L₂ : List (Fin (n + 1) × Fin (n + 1)) := (List.finRange (n + 1)).map fun i => (i, 0)
  have e1 : dug (blank L₁) = Finset.univ.image fun j => ((0 : Fin (n + 1)), j) := by rw [dug_blank]; ext p; simp [L₁]
  have e2 : dug (blank L₂) = Finset.univ.image fun i => (i, (0 : Fin (n + 1))) := by rw [dug_blank]; ext p; simp [L₂]
  have n1 : nearest (blank L₁) = 0 := by
    refine Nat.le_zero.1 ((nearest_le _ 0).trans (le_of_eq ?_))
    unfold left; rw [e1]; simp
  have n2 : nearest (blank L₂) = n := by
    obtain ⟨i, hi⟩ := exists_nearest (blank L₂)
    rw [hi]; unfold left; rw [e2]
    have : (Finset.univ.filter fun j : Fin (n + 1) => (i, j) ∉ Finset.univ.image fun i : Fin (n + 1) => (i, (0 : Fin (n + 1)))) = Finset.univ.erase 0 := by
      ext j; simp [eq_comm]
    rw [this]; simp
  refine ⟨blank L₁, blank L₂, mass_blank _, mass_blank _, ?_, ?_, ?_⟩
  · rw [e1, e2, Finset.card_image_of_injective _ fun a b h => (Prod.ext_iff.1 h).2, Finset.card_image_of_injective _ fun a b h => (Prod.ext_iff.1 h).1]
  · rw [← rows_least hr hh (mass_blank _), n1, due']
  · rw [← rows_least hr hh (mass_blank _), n2]
end Rows

section Stuck
variable {R C : Type} [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C] {c γ r h : ℝ≥0∞}

/-- **A bonus that asks what one step changes never digs.** Let the bonus of a plan be 0 whenever nothing the plan can show changes the expected loss of any plan. A standard deviation of the next value is of this kind, and so is the gain of one
step. With at least two cells to a row and digs dearer than a coin toss, the plan of least loss less bonus is a bet at every episode, and half a bet is lost each time, for ever. On that path every bonus is 0, however large it is elsewhere. Digging one row through costs `c |C|` in all. -/
theorem one_step_stuck [Nonempty R] (hC : 2 ≤ Fintype.card C) (hc : 2⁻¹ < c) (β : Hist (Option (R × C)) Bool → (R × C) ⊕ (R × ZMod 2) → ℝ≥0∞)
    (blind : ∀ H, mass (rows R C c) (even R C) H ≠ 0 → ∀ σ, (∀ u, mass (rows R C c) (even R C) (H ++ [((rows R C c).tree σ).seen u]) ≠ 0 →
      ∀ σ', spend (rows R C c) ((rows R C c).belief (even R C) (H ++ [((rows R C c).tree σ).seen u])) σ' = spend (rows R C c) ((rows R C c).belief (even R C) H) σ') → β H σ = 0)
    (S : Hist (Option (R × C)) Bool → (R × C) ⊕ (R × ZMod 2))
    (plan : ∀ H, mass (rows R C c) (even R C) H ≠ 0 → ∀ σ, spend (rows R C c) ((rows R C c).belief (even R C) H) (S H) - β H (S H) ≤ spend (rows R C c) ((rows R C c).belief (even R C) H) σ - β H σ) (N : ℕ) :
    N * 2⁻¹ ≤ ∫⁻ θ, plain (rows R C c) S N [] θ ∂even R C := by
  have hl : ∀ H : Hist (Option (R × C)) Bool, dug H = ∅ → ∀ i, left H i = Fintype.card C := fun H hH i => by simp [left, hH]
  have hS : ∀ H, mass (rows R C c) (even R C) H ≠ 0 → dug H = ∅ → ∃ b, S H = .inr b := fun H h0 hH => by
    rcases hs : S H with p | b
    · exfalso
      have hP := belief_prob h0
      have h1 : β H (.inl p) = 0 := blind H h0 _ fun u hu σ' => by
        have hP' := belief_prob hu
        rcases σ' with p' | ⟨i, b⟩
        · rw [spend_dig, spend_dig]
        · rw [spend_hidden h0 (by rw [hl H hH]; omega), spend_hidden hu]
          have := (left_dig (c := c) H p u i).1
          rw [hl H hH] at this; omega
      have h2 := plan H h0 (.inr (Classical.arbitrary R, 0))
      rw [hs, h1, tsub_zero, spend_dig, spend_hidden h0 (by rw [hl H hH]; omega)] at h2
      exact absurd (h2.trans tsub_le_self) (not_le.2 hc)
    · exact ⟨b, rfl⟩
  have key : ∀ n H, mass (rows R C c) (even R C) H ≠ 0 → dug H = ∅ → n * 2⁻¹ ≤ ∫⁻ θ, plain (rows R C c) S n H θ ∂(rows R C c).belief (even R C) H := fun n => by
    induction n with
    | zero => intro _ _ _; simp
    | succ n ih =>
      intro H h0 hH
      have hP := belief_prob h0
      obtain ⟨⟨i, b⟩, hb⟩ := hS H h0 hH
      simp only [plain_succ, hb]
      rw [lintegral_add_left ((rows R C c).cost_meas _), ← spend, spend_hidden h0 (by rw [hl H hH]; omega)]
      have h1 := history_tower h0 (.inr (i, b)) (f := fun o _ => if dug (H ++ [o]) = ∅ then (n * 2⁻¹ : ℝ≥0∞) else 0) (g := fun o θ => plain (rows R C c) S n (H ++ [o]) θ) (fun _ => measurable_const) (fun _ => meas_plain S n _) fun o ho => by
        have := belief_prob ho
        rw [lintegral_const, measure_univ, mul_one]
        split_ifs with hd
        · exact ih _ ho hd
        · exact zero_le
      simp only [dug_bet, hH, if_true, lintegral_const, measure_univ, mul_one] at h1
      calc _ = (2⁻¹ : ℝ≥0∞) + n * 2⁻¹ := by push_cast; ring
        _ ≤ _ := add_le_add le_rfl h1
  have := key N [] (by rw [mass_nil]; exact one_ne_zero) (by simp [dug])
  rwa [belief_nil] at this

/-- A rule that always takes the plan `S`. -/
noncomputable def solo {H P : Type*} (S : H → P) (h : H) (σ : P) : ℝ≥0∞ := if σ = S h then 1 else 0

lemma solo_sum {H P : Type*} [Fintype P] (S : H → P) (h : H) : ∑ σ, solo S h σ = 1 := by simp [solo]
lemma solo_mul {H P : Type*} [Fintype P] (S : H → P) (h : H) (f : P → ℝ≥0∞) : ∑ σ, solo S h σ * f σ = f (S h) := by simp [solo]
lemma solo_self {H P : Type*} (S : H → P) (h : H) : solo S h (S h) = 1 := if_pos rfl

/-- **Greedy on the number of cells left in the nearest row.** Any rule that takes a plan of least loss plus discounted critic, with the critic of `rows_critic`, loses at most `(1 + N r) c |C|`, whatever the number of rows. -/
theorem nearest_loss [Nonempty R] (hr : γ + r = 1) (hh : h * r = 1) (S : Hist (Option (R × C)) Bool → (R × C) ⊕ (R × ZMod 2))
    (plan : ∀ H, mass (rows R C c) (even R C) H ≠ 0 → ∀ σ,
      spend (rows R C c) ((rows R C c).belief (even R C) H) (S H) + γ * ∫⁻ θ, ∫⁻ u, due' c γ h (nearest (H ++ [((rows R C c).tree (S H)).seen u])) ∂(rows R C c).draw θ ∂(rows R C c).belief (even R C) H ≤
      spend (rows R C c) ((rows R C c).belief (even R C) H) σ + γ * ∫⁻ θ, ∫⁻ u, due' c γ h (nearest (H ++ [((rows R C c).tree σ).seen u])) ∂(rows R C c).draw θ ∂(rows R C c).belief (even R C) H) (N : ℕ) :
    ∫⁻ θ, (rows R C c).loss (solo S) (fun _ σ => σ) N [] θ ∂even R C ≤ (1 + N * r) * (Fintype.card C * c) := by
  obtain ⟨S₀, hS⟩ := rows_critic (R := R) (C := C) (c := c) hr hh
  have hz : r ≠ 0 := fun h' => by simp [h'] at hh
  have ht : h ≠ ∞ := fun h' => by rw [h', ENNReal.top_mul hz] at hh; exact ENNReal.top_ne_one hh
  have h1 := start_loss (G := rows R C c) (μ := even R C) (q := solo S) (S := S) (V := fun H => due' c γ h (nearest H)) (fun H => solo_sum S H) (κ := 1) (c := 2⁻¹ * h) (ENNReal.mul_ne_top (by simp) ht)
    (fun _ => due_le _) hr (x := fun _ => 0) (d := fun _ => 0) (e := fun _ _ => 0) (fun H _ => by rw [solo_mul, solo_self]; simp) (fun H h0 => by rw [add_zero]; exact (plan H h0 (S₀ H)).trans (hS H h0).1) (fun H h0 σ => by rw [add_zero]; exact (hS H h0).2.1 σ) N
  have h2 : ∀ {f : Hist (Option (R × C)) Bool → (R × C) ⊕ (R × ZMod 2) → ℝ≥0∞}, (∀ H σ, f H σ = 0) → bill (rows R C c) (even R C) (solo S) (fun _ σ => σ) f N = 0 := fun hf => by
    refine Finset.sum_eq_zero fun t _ => le_antisymm ?_ zero_le
    refine (mean_const_le (fun H => solo_sum S H) (c := 0) (fun H θ => ?_) t)
    simp [hf]
  rw [toll, h2 (fun H σ => by simp), h2 (fun _ _ => rfl), one_mul] at h1
  simp only [mul_zero, add_zero] at h1
  refine h1.trans (mul_le_mul_right ((due_cost (hr ▸ le_self_add) _).trans (mul_le_mul_left ?_ _)) _)
  have := nearest_le ([] : Hist (Option (R × C)) Bool) (Classical.arbitrary R)
  exact_mod_cast this.trans (by unfold left; exact Finset.card_le_univ _)

/-- **A bonus for every open cell.** Each cell not yet dug earns the bonus `c`. Whatever plan of least loss less bonus is taken, the loss is at most `c` for every cell there is, needed or not. The critic claims nothing here, so all of it is bonus: with one row this is the
price of the clue, with many rows it is `|R|` times that. -/
theorem doubt_loss [Nonempty R] (S : Hist (Option (R × C)) Bool → (R × C) ⊕ (R × ZMod 2))
    (plan : ∀ H, mass (rows R C c) (even R C) H ≠ 0 → ∀ σ, spend (rows R C c) ((rows R C c).belief (even R C) H) (S H) - (match S H with | .inl p => if p ∈ dug H then 0 else c | .inr _ => 0) ≤
      spend (rows R C c) ((rows R C c).belief (even R C) H) σ - (match σ with | .inl p => if p ∈ dug H then 0 else c | .inr _ => 0)) (N : ℕ) :
    ∫⁻ θ, (rows R C c).loss (solo S) (fun _ σ => σ) N [] θ ∂even R C ≤ Fintype.card (R × C) * c := by
  set β : Hist (Option (R × C)) Bool → (R × C) ⊕ (R × ZMod 2) → ℝ≥0∞ := fun H σ => match σ with | .inl p => if p ∈ dug H then 0 else c | .inr _ => 0 with hβ
  have hq : ∀ H, ∑ σ, solo S H σ = 1 := fun H => solo_sum S H
  have free : ∀ H, mass (rows R C c) (even R C) H ≠ 0 → spend (rows R C c) ((rows R C c).belief (even R C) H) (S H) ≤ β H (S H) := fun H h0 => by
    have hP := belief_prob h0
    rw [← tsub_eq_zero_iff_le]
    refine le_antisymm ?_ zero_le
    by_cases hd : ∃ p, p ∉ dug H
    · obtain ⟨p, hp⟩ := hd
      exact (plan H h0 (.inl p)).trans (by simp [spend_dig, hp])
    · push Not at hd
      obtain ⟨b, hb⟩ := spend_done h0 (i := Classical.arbitrary R) (by simp [left, hd])
      exact (plan H h0 (.inr (Classical.arbitrary R, b))).trans (by simp [hb])
  have h3 := own_loss (G := rows R C c) (μ := even R C) (q := solo S) (S := S) (V := fun _ => 0) hq (F := fun _ => 0) (fun ν _ σ => by simp [after]) (κ := 1) (r := 0) (ρ := 0) (x := fun _ => 0) (β := fun H => β H (S H)) (B := fun _ => 0)
    (fun H _ => by rw [solo_mul, solo_self]; simp) (fun H h0 => by rw [mul_zero, zero_add]; exact free H h0) (fun H _ => zero_le) N
  have h4 : bill (rows R C c) (even R C) (solo S) (fun _ σ => σ) (fun _ _ => 0) N = 0 := by
    refine Finset.sum_eq_zero fun t _ => le_antisymm ?_ zero_le
    exact mean_const_le hq (c := 0) (fun H θ => by simp) t
  have h5 := toll_doubt (G := rows R C c) (μ := even R C) (q := solo S) (S := S) hq (Φ := fun H => (((dug H)ᶜ.card : ℕ) : ℝ≥0∞)) (i := fun H => match S H with | .inl p => if p ∈ dug H then 0 else 1 | .inr _ => 0)
    (β := fun H => β H (S H)) (η := c) (δ := 0) (by simp) (fun H h0 => by
      have hP := belief_prob h0
      rcases hs : S H with p | b
      · simp only [dug_dig, lintegral_const, measure_univ, mul_one]
        by_cases hp : p ∈ dug H
        · simp [hp]
        · have : (insert p (dug H))ᶜ.card + 1 = (dug H)ᶜ.card := by
            have h1 := Finset.card_insert_of_notMem hp
            have h2 := Finset.card_add_card_compl (dug H); have h3 := Finset.card_add_card_compl (insert p (dug H)); omega
          rw [if_neg hp]; exact_mod_cast this.le
      · simp only [dug_bet, lintegral_const, measure_univ, mul_one, add_zero]; exact le_rfl) (fun H h0 σ => by
      have hP := belief_prob h0
      rcases σ with p | b
      · simp only [dug_dig, lintegral_const, measure_univ, mul_one]
        exact_mod_cast Finset.card_le_card (Finset.compl_subset_compl.2 (Finset.subset_insert _ _))
      · simp only [dug_bet, lintegral_const, measure_univ, mul_one]; exact le_rfl) (fun H _ => by
      rw [add_zero]
      simp only [hβ]
      rcases S H with p | b
      · simp only; split_ifs <;> simp
      · simp) N
  simp only [h4, one_mul, add_zero, mul_zero, zero_mul, zero_add] at h3
  refine h3.trans (h5.trans ?_)
  rw [mul_zero, add_zero, mul_comm]
  exact mul_le_mul_left (by exact_mod_cast Finset.card_le_univ _) _
end Stuck

/-! ### Rules played out from the present belief -/

section Follow
variable {Θ J Y Pl I ι : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I] [Fintype Pl]
variable {G : World Θ J Y Pl} {μ : Measure Θ} [IsProbabilityMeasure μ] {S : Hist J Y → Pl} {V d : Hist J Y → ℝ≥0∞} {γ : ℝ≥0∞}

/-- **A rule that always takes the critic's plan needs one condition only.** `S` pays for itself up to `d`. Nothing is asked of the other plans, of the critic's claims or of any other agent. -/
theorem follow_loss (hγ : γ ≤ 1) (fall : ∀ H, mass G μ H ≠ 0 → spend G (G.belief μ H) (S H) + γ * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree (S H)).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H + d H) (N : ℕ) :
    γ ^ N * ∫⁻ θ, G.loss (solo S) (fun _ σ => σ) N [] θ ∂μ ≤ V [] + toll G μ (solo S) S d N := by
  set m := mean G μ (solo S) (fun _ σ => σ) with hm
  have step : ∀ t, m (now G (solo S) fun _ σ => σ) t + γ * m (fun H _ => V H) (t + 1) ≤ m (fun H _ => V H) t + m (fun H _ => ∑ σ, solo S H σ * (if σ = S H then d H else 0)) t := fun t => by
    rw [hm, mean_next, ← mean_mul _ (meas_next V), ← mean_add meas_now, ← mean_add (fun _ => measurable_const)]
    refine mean_le (fun H => (meas_now H).add ((meas_next V H).const_mul _)) (fun _ => measurable_const) (fun H h0 => ?_) t
    have := belief_prob h0
    change ∫⁻ θ, (now G (solo S) (fun _ σ => σ) H θ + γ * next G (solo S) (fun _ σ => σ) V H θ) ∂G.belief μ H ≤ _
    rw [lintegral_add_left (meas_now H), lintegral_const_mul _ (meas_next V H), mean_nxt, mean_now, solo_mul, solo_mul, lintegral_const, measure_univ, mul_one, toll_pt, solo_self, one_mul]
    exact fall H h0
  have key : ∀ n, ∑ t ∈ Finset.range n, γ ^ t * m (now G (solo S) fun _ σ => σ) t + γ ^ n * m (fun H _ => V H) n ≤ V [] + toll G μ (solo S) S d n := fun n => by
    induction n with
    | zero => rw [hm, mean_zero]; simp
    | succ n ih =>
      have h1 : γ ^ n * m (fun H _ => ∑ σ, solo S H σ * (if σ = S H then d H else 0)) n ≤ m (fun H _ => ∑ σ, solo S H σ * (if σ = S H then d H else 0)) n := mul_le_of_le_one_left zero_le (pow_le_one₀ zero_le hγ)
      calc _ = ∑ t ∈ Finset.range n, γ ^ t * m (now G (solo S) fun _ σ => σ) t + γ ^ n * (m (now G (solo S) fun _ σ => σ) n + γ * m (fun H _ => V H) (n + 1)) := by rw [Finset.sum_range_succ, pow_succ]; ring
        _ ≤ ∑ t ∈ Finset.range n, γ ^ t * m (now G (solo S) fun _ σ => σ) t + γ ^ n * (m (fun H _ => V H) n + m (fun H _ => ∑ σ, solo S H σ * (if σ = S H then d H else 0)) n) := add_le_add le_rfl (mul_le_mul_right (step n) _)
        _ = (∑ t ∈ Finset.range n, γ ^ t * m (now G (solo S) fun _ σ => σ) t + γ ^ n * m (fun H _ => V H) n) + γ ^ n * m (fun H _ => ∑ σ, solo S H σ * (if σ = S H then d H else 0)) n := by ring
        _ ≤ (V [] + toll G μ (solo S) S d n) + m (fun H _ => ∑ σ, solo S H σ * (if σ = S H then d H else 0)) n := add_le_add ih h1
        _ = _ := by rw [add_assoc, toll, toll, bill, bill, Finset.sum_range_succ]
  refine le_trans ?_ (key N)
  rw [loss_mean, Finset.mul_sum]
  refine le_trans (Finset.sum_le_sum fun t ht => ?_) le_self_add
  exact mul_le_mul_left (pow_le_pow_of_le_one zero_le hγ (Finset.mem_range.1 ht).le) _

variable (G μ γ) in
/-- Discounted loss expected after the history `H` if the rule `π` is followed from there on. It is the mean over worlds drawn from the belief of what `π`, with its own memory, loses in them. No belief about beliefs is needed. -/
noncomputable def played (π : Hist J Y → Pl) (H : Hist J Y) : ℝ≥0∞ := ∫⁻ θ, ever G γ (fun K => π (H ++ K)) θ ∂G.belief μ H

lemma played_step (π : Hist J Y → Pl) {H : Hist J Y} (h0 : mass G μ H ≠ 0) :
    spend G (G.belief μ H) (π H) + γ * ∫⁻ θ, ∫⁻ u, played G μ γ π (H ++ [(G.tree (π H)).seen u]) ∂G.draw θ ∂G.belief μ H ≤ played G μ γ π H := by
  rw [played]
  simp only [ever_step fun K => π (H ++ K), List.append_nil]
  rw [lintegral_add_left (G.cost_meas _), lintegral_const_mul _ (meas_draw fun u => meas_ever _)]
  refine add_le_add le_rfl (mul_le_mul_right ?_ _)
  refine history_tower h0 (π H) (f := fun o _ => played G μ γ π (H ++ [o])) (g := fun o θ => ever G γ (fun K => π (H ++ o :: K)) θ) (fun _ => measurable_const) (fun _ => meas_ever _) fun o ho => ?_
  have := belief_prob ho
  rw [lintegral_const, measure_univ, mul_one, played]
  simp only [List.append_assoc, List.singleton_append]; exact le_rfl

/-- **As good as the best of several rules, at once.** The critic is the least of the losses that the rules `π i` have when played out from the present belief, and the plan is the one the best of them takes now. With estimates `est` in place of the exact losses,
the one picked is too low by at most `lo` before the plan and, once discounted, too high by at most `hi` after it. The sum of `lo` and `hi` on the rule's own path is added. -/
theorem best_of (hγ : γ ≤ 1) (π : ι → Hist J Y → Pl) (est : ι → Hist J Y → ℝ≥0∞) {lo hi : Hist J Y → ℝ≥0∞}
    (pick : Hist J Y → ι) (hp : ∀ H i, est (pick H) H ≤ est i H) (h1 : ∀ H, mass G μ H ≠ 0 → played G μ γ (π (pick H)) H ≤ est (pick H) H + lo H)
    (h2 : ∀ H, mass G μ H ≠ 0 → γ * ∫⁻ θ, ∫⁻ u, est (pick H) (H ++ [(G.tree (π (pick H) H)).seen u]) ∂G.draw θ ∂G.belief μ H ≤
      γ * ∫⁻ θ, ∫⁻ u, played G μ γ (π (pick H)) (H ++ [(G.tree (π (pick H) H)).seen u]) ∂G.draw θ ∂G.belief μ H + hi H) (N : ℕ) (i : ι) :
    γ ^ N * ∫⁻ θ, G.loss (solo fun H => π (pick H) H) (fun _ σ => σ) N [] θ ∂μ ≤ est i [] + toll G μ (solo fun H => π (pick H) H) (fun H => π (pick H) H) (fun H => lo H + hi H) N := by
  refine (follow_loss (V := fun H => est (pick H) H) (d := fun H => lo H + hi H) hγ (fun H h0 => ?_) N).trans (add_le_add (hp [] i) le_rfl)
  calc _ ≤ spend G (G.belief μ H) (π (pick H) H) + γ * ∫⁻ θ, ∫⁻ u, est (pick H) (H ++ [(G.tree (π (pick H) H)).seen u]) ∂G.draw θ ∂G.belief μ H :=
        add_le_add le_rfl (mul_le_mul_right (lintegral_mono fun θ => lintegral_mono fun u => hp _ _) _)
    _ ≤ spend G (G.belief μ H) (π (pick H) H) + (γ * ∫⁻ θ, ∫⁻ u, played G μ γ (π (pick H)) (H ++ [(G.tree (π (pick H) H)).seen u]) ∂G.draw θ ∂G.belief μ H + hi H) := add_le_add le_rfl (h2 H h0)
    _ ≤ played G μ γ (π (pick H)) H + hi H := by rw [← add_assoc]; exact add_le_add (played_step _ h0) le_rfl
    _ ≤ est (pick H) H + lo H + hi H := add_le_add (h1 H h0) le_rfl
    _ = _ := add_assoc _ _ _

/-- `(1 - 1 / (2 N)) ^ N ≥ 1 / 2`. -/
lemma half_le {N : ℕ} (hN : 0 < N) : (2⁻¹ : ℝ≥0∞) ≤ (1 - ((2 * N : ℕ) : ℝ≥0∞)⁻¹) ^ N := by
  have h0 : (0 : ℝ) < (2 * N : ℕ) := by exact_mod_cast (by omega : 0 < 2 * N)
  have h1 : (1 : ℝ≥0∞) - ((2 * N : ℕ) : ℝ≥0∞)⁻¹ = ENNReal.ofReal (1 - ((2 * N : ℕ) : ℝ)⁻¹) := by
    rw [ENNReal.ofReal_sub _ (by positivity), ENNReal.ofReal_one, ENNReal.ofReal_inv_of_pos h0, ENNReal.ofReal_natCast]
  have h2 : ((2 * N : ℕ) : ℝ)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (by exact_mod_cast (by omega : 1 ≤ 2 * N))
  rw [h1, ← ENNReal.ofReal_pow (sub_nonneg.2 h2), show (2⁻¹ : ℝ≥0∞) = ENNReal.ofReal 2⁻¹ by rw [ENNReal.ofReal_inv_of_pos (by norm_num)]; norm_num]
  refine ENNReal.ofReal_le_ofReal ?_
  have := one_add_mul_le_pow (a := -((2 * N : ℕ) : ℝ)⁻¹) (by linarith) N
  refine le_trans (le_of_eq ?_) (this.trans (le_of_eq (by rw [sub_eq_add_neg])))
  have : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
  push_cast; field_simp; norm_num

/-- **Twice each rule on the list, and a factor against every agent, from every history.** `N` is known, the losses are played out exactly over the horizon `2 N`, and `pick` names a rule of least loss after each history. From any history `H₀` that can come up, the rule loses in
the next `N` episodes at most twice what each `π i` loses from there, discounted. If some rule on the list is within `ρ` of the least discounted loss there, it is within `8 ρ` of every agent. -/
theorem rate_and_factor [Nonempty Pl] {C : ℝ≥0∞} (hC : C ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ C) (π : ι → Hist J Y → Pl) {N : ℕ} (hN : 0 < N) (pick : Hist J Y → ι)
    (hp : ∀ H i, played G μ (1 - ((2 * N : ℕ) : ℝ≥0∞)⁻¹) (π (pick H)) H ≤ played G μ (1 - ((2 * N : ℕ) : ℝ≥0∞)⁻¹) (π i) H) {H₀ : Hist J Y} (hH : mass G μ H₀ ≠ 0) :
    (∀ i, ∫⁻ θ, G.loss (solo fun K => π (pick (H₀ ++ K)) (H₀ ++ K)) (fun _ σ => σ) N [] θ ∂G.belief μ H₀ ≤ 2 * played G μ (1 - ((2 * N : ℕ) : ℝ≥0∞)⁻¹) (π i) H₀) ∧
    ∀ (i : ι) (ρ : ℝ≥0∞), played G μ (1 - ((2 * N : ℕ) : ℝ≥0∞)⁻¹) (π i) H₀ ≤ ρ * least G Set.univ (1 - ((2 * N : ℕ) : ℝ≥0∞)⁻¹) (G.belief μ H₀) →
      ∀ {I : Type} [Fintype I] (w : Hist J Y → I → ℝ≥0∞) (_ : ∀ H, ∑ i, w H i = 1) (s : Hist J Y → I → Pl),
        ∫⁻ θ, G.loss (solo fun K => π (pick (H₀ ++ K)) (H₀ ++ K)) (fun _ σ => σ) N [] θ ∂G.belief μ H₀ ≤ 8 * ρ * ∫⁻ θ, G.loss w s N [] θ ∂G.belief μ H₀ := by
  set γ : ℝ≥0∞ := 1 - ((2 * N : ℕ) : ℝ≥0∞)⁻¹ with hγd
  have hP := belief_prob hH
  have hr : ∀ n : ℕ, 0 < n → (1 - (n : ℝ≥0∞)⁻¹) + (n : ℝ≥0∞)⁻¹ = 1 := fun n hn => tsub_add_cancel_of_le (ENNReal.inv_le_one.2 (by exact_mod_cast hn))
  have hγ : γ ≤ 1 := tsub_le_self
  have ep : ∀ i K, played G (G.belief μ H₀) γ (fun K => π i (H₀ ++ K)) K = played G μ γ (π i) (H₀ ++ K) := fun i K => by simp only [played, belief_append μ hH, List.append_assoc]
  have h0 := fun i => best_of (G := G) (μ := G.belief μ H₀) (lo := fun _ => 0) (hi := fun _ => 0) hγ (fun i K => π i (H₀ ++ K)) (fun i => played G (G.belief μ H₀) γ (fun K => π i (H₀ ++ K))) (fun K => pick (H₀ ++ K))
    (fun K i => by rw [ep, ep]; exact hp _ i) (fun H _ => by rw [add_zero]) (fun H _ => by rw [add_zero]) N i
  have h1 : ∀ i, ∫⁻ θ, G.loss (solo fun K => π (pick (H₀ ++ K)) (H₀ ++ K)) (fun _ σ => σ) N [] θ ∂G.belief μ H₀ ≤ 2 * played G μ γ (π i) H₀ := fun i => by
    have h := h0 i
    have hz : toll G (G.belief μ H₀) (solo fun K => π (pick (H₀ ++ K)) (H₀ ++ K)) (fun K => π (pick (H₀ ++ K)) (H₀ ++ K)) (fun _ => (0 : ℝ≥0∞) + 0) N = 0 := by
      unfold toll bill
      refine Finset.sum_eq_zero fun t _ => le_antisymm ?_ zero_le
      exact mean_const_le (fun H => solo_sum _ H) (c := 0) (fun H θ => by simp) t
    rw [hz, add_zero, ep, List.append_nil] at h
    set L := ∫⁻ θ, G.loss (solo fun K => π (pick (H₀ ++ K)) (H₀ ++ K)) (fun _ σ => σ) N [] θ ∂G.belief μ H₀
    calc L = 2 * (2⁻¹ * L) := by rw [← mul_assoc, ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_mul]
      _ ≤ 2 * (γ ^ N * L) := mul_le_mul_right (mul_le_mul_left (half_le hN) _) _
      _ ≤ _ := mul_le_mul_right h _
  refine ⟨h1, fun i ρ hρ I _ w hw s => ?_⟩
  obtain ⟨g, hg⟩ := exists_plain (G := G) (μ := G.belief μ H₀) (s := s) hw N
  have h2 := least_le hC hc (hr N hN) (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _)) (G.belief μ H₀) (half_pow hN le_rfl) g
  have hN0 : (N : ℝ≥0∞) ≠ 0 := by exact_mod_cast hN.ne'
  have h3 : least G Set.univ γ (G.belief μ H₀) ≤ 2 * least G Set.univ (1 - (N : ℝ≥0∞)⁻¹) (G.belief μ H₀) := by
    have h := scale (G := G) (μ := G.belief μ H₀) (hr N hN) (hr (2 * N) (by omega)) (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _)) (ENNReal.inv_le_inv.2 (by exact_mod_cast (by omega : N ≤ 2 * N)))
    have h4 : ((2 * N : ℕ) : ℝ≥0∞) * ((2 * N : ℕ) : ℝ≥0∞)⁻¹ = 1 := ENNReal.mul_inv_cancel (by exact_mod_cast (by omega : 2 * N ≠ 0)) (ENNReal.natCast_ne_top _)
    calc _ = ((2 * N : ℕ) : ℝ≥0∞) * (((2 * N : ℕ) : ℝ≥0∞)⁻¹ * least G Set.univ γ (G.belief μ H₀)) := by rw [← mul_assoc, h4, one_mul]
      _ ≤ ((2 * N : ℕ) : ℝ≥0∞) * ((N : ℝ≥0∞)⁻¹ * least G Set.univ (1 - (N : ℝ≥0∞)⁻¹) (G.belief μ H₀)) := mul_le_mul_right h _
      _ = 2 * (N * (N : ℝ≥0∞)⁻¹) * least G Set.univ (1 - (N : ℝ≥0∞)⁻¹) (G.belief μ H₀) := by push_cast; ring
      _ = _ := by rw [ENNReal.mul_inv_cancel hN0 (ENNReal.natCast_ne_top _), mul_one]
  calc _ ≤ 2 * (ρ * (2 * (2 * ∫⁻ θ, G.loss w s N [] θ ∂G.belief μ H₀))) := (h1 i).trans (mul_le_mul_right (hρ.trans (mul_le_mul_right (h3.trans (mul_le_mul_right (h2.trans (mul_le_mul_right hg 2)) 2)) _)) _)
    _ = _ := by ring

/-- Discounted loss as a mean of losses over lives of random length. -/
lemma faded_lives {r : ℝ≥0∞} (hr : γ + r = 1) (g : Hist J Y → Pl) (θ : Θ) : ∀ n H, faded G γ g n H θ = γ ^ n * plain G g n H θ + r * ∑ t ∈ Finset.range n, γ ^ t * plain G g (t + 1) H θ
  | 0, H => by simp [faded, plain, World.loss, World.total]
  | n + 1, H => by
    have geo : ∀ n : ℕ, γ ^ n + r * ∑ t ∈ Finset.range n, γ ^ t = 1 := fun n => by
      induction n with
      | zero => simp
      | succ n ih => rw [Finset.sum_range_succ, ← ih, pow_succ]; calc _ = γ ^ n * (γ + r) + r * ∑ t ∈ Finset.range n, γ ^ t := by ring
                       _ = _ := by rw [hr, mul_one]
    have p0 : ∀ K, plain G g 0 K θ = 0 := fun K => by simp [plain, World.loss, World.total]
    set c := G.cost (g H) θ
    set E : ℕ → ℝ≥0∞ := fun t => ∫⁻ u, plain G g t (H ++ [(G.tree (g H)).seen u]) θ ∂G.draw θ with hE
    have e0 : E 0 = 0 := by simp [hE, p0]
    have e1 : ∫⁻ u, faded G γ g n (H ++ [(G.tree (g H)).seen u]) θ ∂G.draw θ = γ ^ n * E n + r * ∑ t ∈ Finset.range n, γ ^ t * E (t + 1) := by
      rw [lintegral_congr fun u => faded_lives hr g θ n _, lintegral_add_left Measurable.of_discrete, lintegral_const_mul _ Measurable.of_discrete, lintegral_const_mul _ Measurable.of_discrete, lintegral_finsetSum _ fun _ _ => Measurable.of_discrete]
      congr 2
      exact Finset.sum_congr rfl fun t _ => lintegral_const_mul _ Measurable.of_discrete
    have sh : ∑ t ∈ Finset.range n, γ ^ (t + 1) * E (t + 1) = γ * ∑ t ∈ Finset.range n, γ ^ t * E (t + 1) := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun t _ => by ring
    simp only [faded, plain_succ]
    change c + γ * _ = γ ^ (n + 1) * (c + E n) + r * ∑ t ∈ Finset.range (n + 1), γ ^ t * (c + E t)
    rw [e1]
    simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul]
    rw [Finset.sum_range_succ' (fun t => γ ^ t * E t), e0, mul_zero, add_zero]
    calc _ = (γ ^ (n + 1) + r * ∑ t ∈ Finset.range (n + 1), γ ^ t) * c + (γ ^ (n + 1) * E n + r * ∑ t ∈ Finset.range n, γ ^ (t + 1) * E (t + 1)) := by
          rw [geo, one_mul, sh]; ring
      _ = _ := by ring

/-- **From a rate to a discounted loss.** What loses at most `A + n B` in `n` episodes, for every `n`, loses at most `A + B / r` with the discount `1 - r`. -/
theorem line_ever {r A B : ℝ≥0∞} (hr : γ + r = 1) (hz : r ≠ 0) (g : Hist J Y → Pl) (h : ∀ n : ℕ, ∫⁻ θ, plain G g n [] θ ∂μ ≤ A + n * B) : ∫⁻ θ, ever G γ g θ ∂μ ≤ A + B * r⁻¹ := by
  have ht : r ≠ ∞ := (le_add_self.trans_lt (hr.trans_lt ENNReal.one_lt_top)).ne
  unfold ever
  rw [lintegral_iSup (fun n => meas_faded g n _) (monotone_nat_of_le_succ fun n θ => faded_mono g θ n [])]
  refine iSup_le fun n => ?_
  have line : ∀ n : ℕ, γ ^ n * (A + n * B) + r * ∑ t ∈ Finset.range n, γ ^ t * (A + (t + 1 : ℕ) * B) = A + B * ∑ t ∈ Finset.range n, γ ^ t := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, Finset.sum_range_succ]
      calc _ = γ ^ n * (A + (n + 1 : ℕ) * B) * (γ + r) + r * ∑ t ∈ Finset.range n, γ ^ t * (A + (t + 1 : ℕ) * B) := by ring
        _ = (γ ^ n * (A + n * B) + r * ∑ t ∈ Finset.range n, γ ^ t * (A + (t + 1 : ℕ) * B)) + B * γ ^ n := by rw [hr, mul_one]; push_cast; ring
        _ = _ := by rw [ih]; ring
  have geo : ∀ n : ℕ, γ ^ n + (∑ t ∈ Finset.range n, γ ^ t) * r = 1 := fun n => by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, ← ih]
      calc _ = γ ^ n * (γ + r) + (∑ t ∈ Finset.range n, γ ^ t) * r := by ring
        _ = _ := by rw [hr, mul_one]
  calc _ = γ ^ n * ∫⁻ θ, plain G g n [] θ ∂μ + r * ∑ t ∈ Finset.range n, γ ^ t * ∫⁻ θ, plain G g (t + 1) [] θ ∂μ := by
        rw [lintegral_congr fun θ => faded_lives hr g θ n [], lintegral_add_left ((meas_plain g n _).const_mul _), lintegral_const_mul _ (meas_plain g n _),
          lintegral_const_mul _ (Finset.measurable_sum _ fun t _ => (meas_plain g _ _).const_mul _), lintegral_finsetSum _ fun t _ => (meas_plain g _ _).const_mul _]
        congr 2
        exact Finset.sum_congr rfl fun t _ => lintegral_const_mul _ (meas_plain g _ _)
    _ ≤ γ ^ n * (A + n * B) + r * ∑ t ∈ Finset.range n, γ ^ t * (A + (t + 1 : ℕ) * B) := add_le_add (mul_le_mul_right (h n) _) (mul_le_mul_right (Finset.sum_le_sum fun t _ => mul_le_mul_right (h (t + 1)) _) _)
    _ = _ := line n
    _ ≤ _ := add_le_add le_rfl (mul_le_mul_right (by
        rw [← one_div, ENNReal.le_div_iff_mul_le (Or.inl hz) (Or.inl ht)]; exact le_add_self.trans (geo n).le) _)

/-- **The rate of the best rule on the list.** If some `π i` loses at most `A + n B` in `n` episodes, for every `n`, the rule of `rate_and_factor` loses at most `2 (A + 2 N B)` in `N`. For a concave rate take the tangent at `2 N`. -/
theorem best_rate [Nonempty Pl] {C : ℝ≥0∞} (hC : C ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ C) (π : ι → Hist J Y → Pl) {N : ℕ} (hN : 0 < N) (pick : Hist J Y → ι)
    (hp : ∀ H i, played G μ (1 - ((2 * N : ℕ) : ℝ≥0∞)⁻¹) (π (pick H)) H ≤ played G μ (1 - ((2 * N : ℕ) : ℝ≥0∞)⁻¹) (π i) H) (i : ι) {A B : ℝ≥0∞} (h : ∀ n : ℕ, ∫⁻ θ, plain G (π i) n [] θ ∂μ ≤ A + n * B) :
    ∫⁻ θ, G.loss (solo fun H => π (pick H) H) (fun _ σ => σ) N [] θ ∂μ ≤ 2 * (A + 2 * N * B) := by
  have h1 := (rate_and_factor hC hc π hN pick hp (H₀ := []) (by rw [mass_nil]; exact one_ne_zero)).1 i
  simp only [belief_nil, List.nil_append, played] at h1
  refine h1.trans (mul_le_mul_right ((line_ever (tsub_add_cancel_of_le (ENNReal.inv_le_one.2 (by exact_mod_cast (by omega : 1 ≤ 2 * N)))) (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _)) (π i) h).trans (le_of_eq ?_)) _)
  rw [inv_inv]; push_cast; ring
end Follow

end Bamdp.Target.Critic
#print axioms Bamdp.Target.Critic.own_loss
#print axioms Bamdp.Target.Critic.start_loss
#print axioms Bamdp.Target.Critic.toll_doubt
#print axioms Bamdp.Target.Critic.toll_root
#print axioms Bamdp.Target.Critic.bonus_loss
#print axioms Bamdp.Target.Critic.critic_exact
#print axioms Bamdp.Target.Critic.scale
#print axioms Bamdp.Target.Critic.rows_critic
#print axioms Bamdp.Target.Critic.rows_least
#print axioms Bamdp.Target.Critic.total_blind
#print axioms Bamdp.Target.Critic.one_step_stuck
#print axioms Bamdp.Target.Critic.nearest_loss
#print axioms Bamdp.Target.Critic.doubt_loss
#print axioms Bamdp.Target.Critic.follow_loss
#print axioms Bamdp.Target.Critic.best_of
#print axioms Bamdp.Target.Critic.rate_and_factor
#print axioms Bamdp.Target.Critic.line_ever
#print axioms Bamdp.Target.Critic.best_rate
