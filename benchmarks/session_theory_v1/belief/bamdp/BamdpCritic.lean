import BamdpBeliefOnly

/-!
# A learned critic

`BamdpBeliefOnly` shares the loss among campaigns and uses the exact least loss `least γ` as a potential. Here the potential is any bounded function `V` of what was seen, and the campaign's plan `S` any plan. The rule draws plans
with chances `q`, of which `S` gets at least the share `κ` of the loss. How much is lost to errors of `V`, and on whose path?

`critic_ratio`, `critic_loss`: let `γ = 1 - 2 ^ -k` and `N` lie between `2 ^ k` and `2 ^ (k + 1)`. Then
  loss of the rule ≤ (6 · loss of any other agent + 6 b + 3 e' + d + 2 e + x) / κ,   with `a = 1`, and each error summed over the `N` episodes in the mean:
* `d`, own path: loss of `S` plus `γ` times the critic after it, less the critic now. The plan does not pay for itself: the critic claims too little loss now or too much after. Charged when `S` is drawn. When another plan is drawn its `e` is charged instead.
* `e`, own path: how far a plan raises the critic in the mean, for every plan drawn.
* `x`, own path: what `S` is short of its share. `learned_shares` bounds it by the errors of the estimated losses.
* `b`, path of the other agent: the critic less the loss of the plan that agent takes and `γ` times the critic after it. The critic claims too much loss now or too little after.
* `e'`, path of the other agent: how far that agent's plans raise the critic.
Errors on histories that neither agent comes to are free, and so are all errors of the critics for other horizons. `a < 1` allows for a critic that counts only the part `a` of each loss.
`life_ratio`: weaker conditions suffice. The errors `d` may cancel over the rule's whole life, and so may `b` along the other agent's life with weights `γ ^ t`. For `e` only the largest rise of the mean above the start counts. The three sums on the rule's own path (`d`, `e`, `x`) can be worked out under its belief. They are not seen directly, since a loss against knowing the world is
never shown. `b` and `e'` need the other agent's path as well.
`exact_errors`: the exact least loss meets all conditions without error, in every world with bounded loss. So `critic_loss` with a bound on the loss gives back the factor `6 / κ`.
`memory_errors`: for a critic that reads a memory `m H` in place of the history. It is enough that the memory predicts the loss of each plan and the mean of `v` at the next memory as well as the full history does,
up to `ε` and `η`, and that `v` solves the three conditions within the memory's own model. The errors are then `d, b ≤ ε + γ η` and `e ≤ η`. It need not predict what is seen. The condition that no plan raises `v` has to be asked for: a memory that forgets can lose
it, while the least loss as a function of the belief always has it (`least_info`).
`cells_silent`, `cells_charge`: a natural memory that fails. Two hidden bits, a dig costs `c` and shows one, and a bet is on their sum. After the first dig the expected loss of every plan is what it was, so a critic that reads only expected losses does not
move, and the dig is charged in full, `c` up to the discount, unless the critic claims at least about `c / (1 - γ)`, and then `b` pays.

Proof. Two sums. On the rule's path what `S` costs is at most the fall of the critic, and that is at most its start (`sum_fall`). On the other agent's path the start is at most that agent's loss plus half the start, as `γ ^ N ≤ 1 / 2` (`sum_claim`).

Compare `BamdpFrozen`: there the critic is for one episode with a bonus and one true world. Here it is for the whole life, and `μ` is the law of worlds under which the errors are measured. Both charge one side of the error on the agent's path and the other side
on the path of the agent compared with. Approximate information states (Subramanian et al. 2022) ask for much the same two predictions as `memory_errors`.

What it does not say.
* How to learn such a critic, or that fitting it to the rule's own data makes `b` small.
* `1 / κ` multiplies the errors too. In the small problems computed so far the harm was about `d` itself.
* `cells_charge` shows that the inequality fails, not that every rule with that memory does badly. Digging a random cell finishes there too.
-/

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.Target.Critic

/-! ### Two sums -/

section Sums
open Finset

/-- What campaign `S` costs the rule. `v t` is the mean of the critic at episode `t`. -/
lemma sum_fall {a γ r D E : ℝ≥0∞} (hr : γ + r = 1) {P v : ℕ → ℝ≥0∞} {N : ℕ} (hv : ∀ t ≤ N, v t ≠ ∞)
    (fall : ∑ t ∈ range N, (a * P t + γ * v (t + 1)) ≤ ∑ t ∈ range N, v t + D) (rise : ∀ t ≤ N, v t ≤ v 0 + E) :
    a * ∑ t ∈ range N, P t ≤ (1 + N * r) * v 0 + D + N * r * E := by
  have h1 : a * ∑ t ∈ range N, P t + ∑ t ∈ range N, v (t + 1) ≤ ∑ t ∈ range N, v t + D + r * ∑ t ∈ range N, v (t + 1) := by
    calc _ = ∑ t ∈ range N, (a * P t + γ * v (t + 1)) + r * ∑ t ∈ range N, v (t + 1) := by
          rw [sum_add_distrib, ← mul_sum, ← mul_sum, add_assoc, ← add_mul, hr, one_mul]
      _ ≤ _ := add_le_add fall le_rfl
  have h2 : ∑ t ∈ range N, v (t + 1) + v 0 = ∑ t ∈ range N, v t + v N := by rw [← sum_range_succ', sum_range_succ]
  have h3 : r * ∑ t ∈ range N, v (t + 1) ≤ N * r * (v 0 + E) := by
    calc _ ≤ r * ∑ _t ∈ range N, (v 0 + E) := mul_le_mul_right (sum_le_sum fun t ht => rise _ (mem_range.1 ht)) _
      _ = _ := by rw [sum_const, card_range, nsmul_eq_mul]; ring
  have hf : ∑ t ∈ range N, v t ≠ ∞ := ENNReal.sum_ne_top.2 fun t ht => hv t (mem_range.1 ht).le
  refine (ENNReal.add_le_add_iff_left hf).1 ?_
  calc _ ≤ a * ∑ t ∈ range N, P t + (∑ t ∈ range N, v t + v N) := by rw [add_comm]; exact add_le_add le_rfl le_self_add
    _ = (a * ∑ t ∈ range N, P t + ∑ t ∈ range N, v (t + 1)) + v 0 := by rw [← h2]; ring
    _ ≤ (∑ t ∈ range N, v t + D + N * r * (v 0 + E)) + v 0 := add_le_add (h1.trans (add_le_add le_rfl h3)) le_rfl
    _ = _ := by ring

/-- The critic claims no more at the start than the other agent loses, up to its own errors on that agent's path. -/
lemma sum_claim {γ B E : ℝ≥0∞} (hγ : γ ≤ 1) {l v : ℕ → ℝ≥0∞} {N : ℕ} (hv : ∀ t ≤ N, v t ≠ ∞) (hN : γ ^ N ≤ 2⁻¹)
    (bell : ∑ t ∈ range N, γ ^ t * v t ≤ ∑ t ∈ range N, γ ^ t * (l t + γ * v (t + 1)) + B) (rise : v N ≤ v 0 + E) :
    v 0 ≤ 2 * ∑ t ∈ range N, l t + 2 * B + E := by
  have hg : ∀ t, γ ^ t ≤ 1 := fun t => pow_le_one₀ zero_le hγ
  have hf : ∑ t ∈ range N, γ ^ (t + 1) * v (t + 1) ≠ ∞ :=
    ENNReal.sum_ne_top.2 fun t ht => ENNReal.mul_ne_top (ne_top_of_le_ne_top ENNReal.one_ne_top (hg _)) (hv _ (mem_range.1 ht))
  have h1 : ∑ t ∈ range N, γ ^ (t + 1) * v (t + 1) + v 0 = ∑ t ∈ range N, γ ^ t * v t + γ ^ N * v N := by
    have := sum_range_succ' (fun t => γ ^ t * v t) N
    rw [pow_zero, one_mul] at this
    rw [← this, sum_range_succ]
  have h2 : v 0 ≤ ∑ t ∈ range N, l t + B + γ ^ N * v N := by
    refine (ENNReal.add_le_add_iff_left hf).1 ?_
    calc _ ≤ ∑ t ∈ range N, γ ^ t * (l t + γ * v (t + 1)) + B + γ ^ N * v N := by rw [h1]; exact add_le_add bell le_rfl
      _ = ∑ t ∈ range N, γ ^ t * l t + ∑ t ∈ range N, γ ^ (t + 1) * v (t + 1) + B + γ ^ N * v N := by
          rw [← sum_add_distrib]; congr 2; exact sum_congr rfl fun t _ => by ring
      _ ≤ ∑ t ∈ range N, l t + ∑ t ∈ range N, γ ^ (t + 1) * v (t + 1) + B + γ ^ N * v N := by
          refine add_le_add (add_le_add (add_le_add (sum_le_sum fun t _ => ?_) le_rfl) le_rfl) le_rfl
          exact mul_le_of_le_one_left zero_le (hg t)
      _ = _ := by ring
  have h3 : 2 * (γ ^ N * v N) ≤ v 0 + E := by
    calc _ ≤ 2 * (2⁻¹ * (v 0 + E)) := mul_le_mul_right (mul_le_mul' hN rise) _
      _ = _ := by rw [← mul_assoc, ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_mul]
  refine (ENNReal.add_le_add_iff_left (hv 0 (Nat.zero_le _))).1 ?_
  calc v 0 + v 0 = 2 * v 0 := (two_mul _).symm
    _ ≤ 2 * (∑ t ∈ range N, l t + B + γ ^ N * v N) := mul_le_mul_right h2 _
    _ = 2 * ∑ t ∈ range N, l t + 2 * B + 2 * (γ ^ N * v N) := by ring
    _ ≤ 2 * ∑ t ∈ range N, l t + 2 * B + (v 0 + E) := add_le_add le_rfl h3
    _ = _ := by ring
end Sums

section Path
variable {Θ J Y Pl I : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I]
variable {G : World Θ J Y Pl} {μ : Measure Θ} {w : Hist J Y → I → ℝ≥0∞} {s : Hist J Y → I → Pl} {f g : Hist J Y → Θ → ℝ≥0∞}

/-! ### Means along the path of an agent -/

variable (G w s) in
/-- Mean of `f` after `t` more episodes of the agent `w`, `s` in world `θ`. -/
noncomputable def later (f : Hist J Y → Θ → ℝ≥0∞) : ℕ → Hist J Y → Θ → ℝ≥0∞
  | 0, H, θ => f H θ
  | t + 1, H, θ => ∑ i, w H i * ∫⁻ u, later f t (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ

variable (G μ w s) in
/-- Mean of `f` at episode `t` of the agent, over worlds and over what it has seen. -/
noncomputable def mean (f : Hist J Y → Θ → ℝ≥0∞) (t : ℕ) : ℝ≥0∞ := ∫⁻ θ, later G w s f t [] θ ∂μ

variable (G) in
/-- Loss of the agent's next episode. -/
noncomputable def now (w : Hist J Y → I → ℝ≥0∞) (s : Hist J Y → I → Pl) (H : Hist J Y) (θ : Θ) : ℝ≥0∞ := ∑ i, w H i * G.cost (s H i) θ

variable (G) in
/-- Mean of `V` after the agent's next episode. -/
noncomputable def next (w : Hist J Y → I → ℝ≥0∞) (s : Hist J Y → I → Pl) (V : Hist J Y → ℝ≥0∞) (H : Hist J Y) (θ : Θ) : ℝ≥0∞ :=
  ∑ i, w H i * ∫⁻ u, V (H ++ [(G.tree (s H i)).seen u]) ∂G.draw θ

lemma meas_later (hf : ∀ H, Measurable (f H)) : ∀ t H, Measurable (later G w s f t H)
  | 0, H => hf H
  | t + 1, _ => Finset.measurable_sum _ fun _ _ => (meas_draw fun _ => meas_later hf t _).const_mul _

lemma meas_now (H : Hist J Y) : Measurable (now G w s H) := Finset.measurable_sum _ fun _ _ => (G.cost_meas _).const_mul _
lemma meas_next (V : Hist J Y → ℝ≥0∞) (H : Hist J Y) : Measurable (next G w s V H) :=
  Finset.measurable_sum _ fun _ _ => (meas_draw (f := fun u _ => V (H ++ [(G.tree (s H _)).seen u])) fun _ => measurable_const).const_mul _

lemma later_add (θ : Θ) : ∀ t H, later G w s (fun H θ => f H θ + g H θ) t H θ = later G w s f t H θ + later G w s g t H θ
  | 0, _ => rfl
  | t + 1, H => by
    simp only [later, later_add θ t]
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [lintegral_add_left Measurable.of_discrete, mul_add]

lemma later_mul (c : ℝ≥0∞) (θ : Θ) : ∀ t H, later G w s (fun H θ => c * f H θ) t H θ = c * later G w s f t H θ
  | 0, _ => rfl
  | t + 1, H => by
    simp only [later, later_mul c θ t]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by rw [lintegral_const_mul _ Measurable.of_discrete, mul_left_comm]

lemma mean_add (hf : ∀ H, Measurable (f H)) (t : ℕ) : mean G μ w s (fun H θ => f H θ + g H θ) t = mean G μ w s f t + mean G μ w s g t := by
  simp only [mean, later_add]; exact lintegral_add_left (meas_later hf t _) _

lemma mean_mul (c : ℝ≥0∞) (hf : ∀ H, Measurable (f H)) (t : ℕ) : mean G μ w s (fun H θ => c * f H θ) t = c * mean G μ w s f t := by
  simp only [mean, later_mul]; exact lintegral_const_mul _ (meas_later hf t _)

lemma later_next (V : Hist J Y → ℝ≥0∞) (θ : Θ) : ∀ t H, later G w s (fun H _ => V H) (t + 1) H θ = later G w s (next G w s V) t H θ
  | 0, _ => rfl
  | t + 1, H => by rw [later, later]; exact Finset.sum_congr rfl fun i _ => by congr 1; exact lintegral_congr fun u => later_next V θ t _

lemma mean_next (V : Hist J Y → ℝ≥0∞) (t : ℕ) : mean G μ w s (fun H _ => V H) (t + 1) = mean G μ w s (next G w s V) t := by
  simp only [mean, later_next]

lemma loss_later (θ : Θ) : ∀ n H, G.loss w s n H θ = ∑ t ∈ Finset.range n, later G w s (now G w s) t H θ
  | 0, _ => rfl
  | n + 1, H => by
    rw [Finset.sum_range_succ', World.loss, World.total]
    simp only [later]
    rw [Finset.sum_comm, now, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [lintegral_add_left Measurable.of_discrete, lintegral_const, measure_univ, mul_one, ← Finset.mul_sum, ← mul_add, add_comm]
    congr 2
    rw [← lintegral_finsetSum _ fun t _ => Measurable.of_discrete]
    exact lintegral_congr fun u => loss_later θ n _

/-- The loss of an agent is the sum of its means. -/
lemma loss_mean (N : ℕ) : ∫⁻ θ, G.loss w s N [] θ ∂μ = ∑ t ∈ Finset.range N, mean G μ w s (now G w s) t := by
  simp only [loss_later, mean]
  exact lintegral_finsetSum _ fun t _ => meas_later meas_now t _

/-- What holds under every belief that can come up holds in the mean. -/
lemma mean_le [IsProbabilityMeasure μ] (hf : ∀ H, Measurable (f H)) (hg : ∀ H, Measurable (g H))
    (h : ∀ H, mass G μ H ≠ 0 → ∫⁻ θ, f H θ ∂G.belief μ H ≤ ∫⁻ θ, g H θ ∂G.belief μ H) (t : ℕ) : mean G μ w s f t ≤ mean G μ w s g t := by
  have key : ∀ t H, ∫⁻ θ, G.like H θ * later G w s f t H θ ∂μ ≤ ∫⁻ θ, G.like H θ * later G w s g t H θ ∂μ := by
    intro t
    induction t with
    | zero =>
      intro H
      by_cases h0 : mass G μ H = 0
      · rw [like_zero h0]; exact zero_le
      · simp only [later]; rw [like_lintegral h0 (hf H), like_lintegral h0 (hg H)]; exact mul_le_mul_right (h H h0) _
    | succ t ih =>
      intro H
      have e : ∀ {f : Hist J Y → Θ → ℝ≥0∞}, (∀ H, Measurable (f H)) → ∫⁻ θ, G.like H θ * later G w s f (t + 1) H θ ∂μ =
          ∑ i, w H i * ∫⁻ θ, G.like H θ * ∫⁻ u, later G w s f t (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ ∂μ := fun hf => by
        simp only [later, Finset.mul_sum]
        have m := fun i => like_mul (G := G) H (meas_draw (G := G) fun u => meas_later (G := G) (w := w) (s := s) hf t (H ++ [(G.tree (s H i)).seen u]))
        rw [Finset.sum_congr rfl fun i _ => (lintegral_const_mul (w H i) (m i)).symm, ← lintegral_finsetSum _ fun i _ => (m i).const_mul _]
        exact lintegral_congr fun θ => Finset.sum_congr rfl fun i _ => mul_left_comm _ _ _
      rw [e hf, e hg]
      refine Finset.sum_le_sum fun i _ => mul_le_mul_right ?_ _
      exact split_le H _ (fun u u' hu => by rw [hu]) (fun u u' hu => by rw [hu]) (fun u => meas_later hf t _) (fun u => meas_later hg t _) fun u => ih _
  simpa [World.like, mean] using key t []

lemma mean_now (H : Hist J Y) : ∫⁻ θ, now G w s H θ ∂G.belief μ H = ∑ i, w H i * spend G (G.belief μ H) (s H i) := by
  simp only [now, spend]
  rw [lintegral_finsetSum _ fun i _ => (G.cost_meas _).const_mul _]
  exact Finset.sum_congr rfl fun i _ => lintegral_const_mul _ (G.cost_meas _)

lemma mean_nxt (V : Hist J Y → ℝ≥0∞) (H : Hist J Y) :
    ∫⁻ θ, next G w s V H θ ∂G.belief μ H = ∑ i, w H i * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree (s H i)).seen u]) ∂G.draw θ ∂G.belief μ H := by
  have m : ∀ σ, Measurable fun θ => ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ := fun σ => meas_draw (G := G) (f := fun u _ => V (H ++ [(G.tree σ).seen u])) fun _ => measurable_const
  simp only [next]
  rw [lintegral_finsetSum _ fun i _ => (m _).const_mul _]
  exact Finset.sum_congr rfl fun i _ => lintegral_const_mul _ (m _)

lemma mean_const_le [IsProbabilityMeasure μ] (hw : ∀ H, ∑ i, w H i = 1) {c : ℝ≥0∞} (h : ∀ H θ, f H θ ≤ c) (t : ℕ) : mean G μ w s f t ≤ c := by
  have key : ∀ t H θ, later G w s f t H θ ≤ c := by
    intro t
    induction t with
    | zero => exact h
    | succ t ih =>
      intro H θ
      calc _ ≤ ∑ i, w H i * c := Finset.sum_le_sum fun i _ => mul_le_mul_right ((lintegral_mono fun u => ih _ θ).trans (by simp)) _
        _ = c := by rw [← Finset.sum_mul, hw, one_mul]
  exact (lintegral_mono fun θ => key t [] θ).trans (by simp)

/-- If no plan raises `V` by more than `e` in the mean, no agent raises it by more than the sum of `e` on its path. -/
lemma rise_sum [IsProbabilityMeasure μ] (hw : ∀ H, ∑ i, w H i = 1) {V : Hist J Y → ℝ≥0∞} {e : Hist J Y → Pl → ℝ≥0∞}
    (rise : ∀ H, mass G μ H ≠ 0 → ∀ σ, ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H + e H σ) :
    ∀ t, mean G μ w s (fun H _ => V H) t ≤ V [] + ∑ i ∈ Finset.range t, mean G μ w s (fun H _ => ∑ i, w H i * e H (s H i)) i
  | 0 => by simp [mean, later]
  | t + 1 => by
    rw [Finset.sum_range_succ, ← add_assoc, mean_next]
    refine le_trans ?_ (add_le_add (rise_sum hw rise t) le_rfl)
    rw [← mean_add fun _ => measurable_const]
    refine mean_le (meas_next V) (fun _ => measurable_const) (fun H h0 => ?_) t
    have := belief_prob h0
    rw [mean_nxt, lintegral_const, measure_univ, mul_one]
    calc _ ≤ ∑ i, w H i * (V H + e H (s H i)) := Finset.sum_le_sum fun i _ => mul_le_mul_right (rise H h0 _) _
      _ = _ := by simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul]; rw [hw, one_mul]

lemma mean_zero [IsProbabilityMeasure μ] (V : Hist J Y → ℝ≥0∞) : mean G μ w s (fun H _ => V H) 0 = V [] := by simp [mean, later]

end Path

/-! ### A learned critic -/

section Rule
variable {Θ J Y Pl I : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I] [Fintype Pl]
variable {G : World Θ J Y Pl} {μ : Measure Θ} [IsProbabilityMeasure μ] {q : Hist J Y → Pl → ℝ≥0∞} {S : Hist J Y → Pl} {V : Hist J Y → ℝ≥0∞}
variable {w : Hist J Y → I → ℝ≥0∞} {s : Hist J Y → I → Pl}

variable (G q S) in
/-- The part of the next loss that comes from drawing the plan `S`. -/
noncomputable def paid (H : Hist J Y) (θ : Θ) : ℝ≥0∞ := q H (S H) * G.cost (S H) θ

variable (G μ w s) in
/-- Sum of the charges `x` on the path of an agent over `N` episodes. -/
noncomputable def bill (x : Hist J Y → Pl → ℝ≥0∞) (N : ℕ) : ℝ≥0∞ := ∑ t ∈ Finset.range N, mean G μ w s (fun H _ => ∑ i, w H i * x H (s H i)) t

/-- **Only sums over a life count.** `V` is any function of what was seen, and `S` any plan. -/
theorem life_ratio {κ a γ r D E Sh B E' c : ℝ≥0∞} {N : ℕ} (hq : ∀ H, ∑ σ, q H σ = 1) (hw : ∀ H, ∑ i, w H i = 1) (hc : c ≠ ∞) (hV : ∀ H, V H ≤ c) (hr : γ + r = 1) (hN : γ ^ N ≤ 2⁻¹)
    (share : κ * ∑ t ∈ Finset.range N, mean G μ q (fun _ σ => σ) (now G q fun _ σ => σ) t ≤ ∑ t ∈ Finset.range N, mean G μ q (fun _ σ => σ) (paid G q S) t + Sh)
    (fall : ∑ t ∈ Finset.range N, (a * mean G μ q (fun _ σ => σ) (paid G q S) t + γ * mean G μ q (fun _ σ => σ) (fun H _ => V H) (t + 1)) ≤ ∑ t ∈ Finset.range N, mean G μ q (fun _ σ => σ) (fun H _ => V H) t + D)
    (rise : ∀ t ≤ N, mean G μ q (fun _ σ => σ) (fun H _ => V H) t ≤ V [] + E)
    (bell : ∑ t ∈ Finset.range N, γ ^ t * mean G μ w s (fun H _ => V H) t ≤ ∑ t ∈ Finset.range N, γ ^ t * (mean G μ w s (now G w s) t + γ * mean G μ w s (fun H _ => V H) (t + 1)) + B)
    (rise' : mean G μ w s (fun H _ => V H) N ≤ V [] + E') :
    a * κ * ∫⁻ θ, G.loss q (fun _ σ => σ) N [] θ ∂μ ≤ (1 + N * r) * (2 * ∫⁻ θ, G.loss w s N [] θ ∂μ + 2 * B + E') + D + N * r * E + a * Sh := by
  have hγ : γ ≤ 1 := hr ▸ le_self_add
  have f1 : ∀ t ≤ N, mean G μ q (fun _ σ => σ) (fun H _ => V H) t ≠ ∞ := fun t _ => ne_top_of_le_ne_top hc (mean_const_le hq (fun H _ => hV H) t)
  have f2 : ∀ t ≤ N, mean G μ w s (fun H _ => V H) t ≠ ∞ := fun t _ => ne_top_of_le_ne_top hc (mean_const_le hw (fun H _ => hV H) t)
  have h1 := sum_fall hr f1 fall (by simpa only [mean_zero] using rise)
  have h2 := sum_claim hγ f2 hN bell (by simpa only [mean_zero] using rise')
  rw [mean_zero] at h1 h2
  rw [← loss_mean] at h2 share
  calc _ = a * (κ * ∫⁻ θ, G.loss q (fun _ σ => σ) N [] θ ∂μ) := mul_assoc _ _ _
    _ ≤ a * (∑ t ∈ Finset.range N, mean G μ q (fun _ σ => σ) (paid G q S) t + Sh) := mul_le_mul_right share _
    _ = a * ∑ t ∈ Finset.range N, mean G μ q (fun _ σ => σ) (paid G q S) t + a * Sh := mul_add _ _ _
    _ ≤ (1 + N * r) * V [] + D + N * r * E + a * Sh := add_le_add h1 le_rfl
    _ ≤ _ := by gcongr

/-- **A critic that is wrong by `d`, `e`, `b` after each history.** `now` and `next` are taken under the true posterior.
* `d`: how far the plan `S` fails to pay for itself. Charged on the rule's own path, only when the rule draws `S`.
* `e`: how far another plan raises the critic. Charged on the rule's own path, when it is drawn, and once more for all plans times `N r`. Charged on the other agent's path too.
* `b`: how far the critic claims more than a plan and what follows it. Charged on the other agent's path only.
* `x`: how far the plan `S` falls short of its share of the loss. Charged on the rule's own path. -/
theorem critic_ratio {κ a γ r c : ℝ≥0∞} {N : ℕ} {d x : Hist J Y → ℝ≥0∞} {e b : Hist J Y → Pl → ℝ≥0∞} (hq : ∀ H, ∑ σ, q H σ = 1) (hw : ∀ H, ∑ i, w H i = 1) (hc : c ≠ ∞) (hV : ∀ H, V H ≤ c)
    (hr : γ + r = 1) (hN : γ ^ N ≤ 2⁻¹)
    (share : ∀ H, mass G μ H ≠ 0 → κ * ∑ σ, q H σ * spend G (G.belief μ H) σ ≤ q H (S H) * spend G (G.belief μ H) (S H) + x H)
    (fall : ∀ H, mass G μ H ≠ 0 → a * spend G (G.belief μ H) (S H) + γ * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree (S H)).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H + d H)
    (rise : ∀ H, mass G μ H ≠ 0 → ∀ σ, ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H + e H σ)
    (bell : ∀ H, mass G μ H ≠ 0 → ∀ σ, V H ≤ spend G (G.belief μ H) σ + γ * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H + b H σ) :
    a * κ * ∫⁻ θ, G.loss q (fun _ σ => σ) N [] θ ∂μ ≤ (1 + N * r) * (2 * ∫⁻ θ, G.loss w s N [] θ ∂μ + 2 * bill G μ w s b N + bill G μ w s e N) +
      bill G μ q (fun _ σ => σ) (fun H σ => if σ = S H then d H else e H σ) N + N * r * bill G μ q (fun _ σ => σ) e N + a * bill G μ q (fun _ σ => σ) (fun H _ => x H) N := by
  have hγ : γ ≤ 1 := hr ▸ le_self_add
  have mV : ∀ (V : Hist J Y → ℝ≥0∞) (H : Hist J Y), Measurable fun _ : Θ => V H := fun _ _ => measurable_const
  have r1 := rise_sum (μ := μ) (w := q) (s := fun _ σ => σ) hq rise
  have r2 := rise_sum (μ := μ) (w := w) (s := s) hw rise
  have hmono : ∀ {t}, t ≤ N → ∀ f : ℕ → ℝ≥0∞, ∑ i ∈ Finset.range t, f i ≤ ∑ i ∈ Finset.range N, f i := fun h f => Finset.sum_le_sum_of_subset (Finset.range_mono h)
  refine life_ratio (S := S) hq hw hc hV hr hN ?_ ?_ (fun t ht => (r1 t).trans (add_le_add le_rfl (hmono ht _))) ?_ (r2 N)
  · rw [Finset.mul_sum, bill, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun t _ => ?_
    have mp : ∀ H, Measurable (paid G q S H) := fun H => (G.cost_meas _).const_mul _
    rw [← mean_mul _ meas_now, ← mean_add (f := paid G q S) mp]
    refine mean_le (fun H => (meas_now H).const_mul _) (fun H => (mp H).add measurable_const) (fun H h0 => ?_) t
    have := belief_prob h0
    change ∫⁻ θ, κ * now G q (fun _ σ => σ) H θ ∂G.belief μ H ≤ ∫⁻ θ, (paid G q S H θ + ∑ σ, q H σ * x H) ∂G.belief μ H
    rw [lintegral_const_mul _ (meas_now H), mean_now, lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one, ← Finset.sum_mul, hq, one_mul]
    simp only [paid]
    rw [lintegral_const_mul _ (G.cost_meas _)]
    exact share H h0
  · rw [bill, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun t _ => ?_
    have mp : ∀ H, Measurable (paid G q S H) := fun H => (G.cost_meas _).const_mul _
    rw [mean_next, ← mean_mul _ mp, ← mean_mul _ (meas_next V),
      ← mean_add (f := fun H θ => a * paid G q S H θ) fun H => (mp H).const_mul _, ← mean_add (mV V)]
    refine mean_le (fun H => ((mp H).const_mul _).add ((meas_next V H).const_mul _)) (fun H => (mV V H).add measurable_const) (fun H h0 => ?_) t
    have := belief_prob h0
    change ∫⁻ θ, (a * paid G q S H θ + γ * next G q (fun _ σ => σ) V H θ) ∂G.belief μ H ≤ ∫⁻ _, (V H + ∑ σ, q H σ * if σ = S H then d H else e H σ) ∂G.belief μ H
    rw [lintegral_add_left ((mp H).const_mul _), lintegral_const_mul _ (mp H), lintegral_const_mul _ (meas_next V H), mean_nxt, lintegral_const, measure_univ, mul_one]
    simp only [paid]
    rw [lintegral_const_mul _ (G.cost_meas _), ← Finset.add_sum_erase _ _ (Finset.mem_univ (S H)), ← Finset.add_sum_erase (Finset.univ) (fun σ => q H σ * if σ = S H then d H else e H σ) (Finset.mem_univ (S H)), if_pos rfl]
    set nx : Pl → ℝ≥0∞ := fun σ => ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H with hnx
    calc a * (q H (S H) * spend G (G.belief μ H) (S H)) + γ * (q H (S H) * nx (S H) + ∑ σ ∈ Finset.univ.erase (S H), q H σ * nx σ)
        = q H (S H) * (a * spend G (G.belief μ H) (S H) + γ * nx (S H)) + ∑ σ ∈ Finset.univ.erase (S H), γ * (q H σ * nx σ) := by rw [← Finset.mul_sum]; ring
      _ ≤ q H (S H) * (V H + d H) + ∑ σ ∈ Finset.univ.erase (S H), q H σ * (V H + if σ = S H then d H else e H σ) := by
          refine add_le_add (mul_le_mul_right (fall H h0) _) (Finset.sum_le_sum fun σ hσ => ?_)
          rw [if_neg (Finset.ne_of_mem_erase hσ)]
          exact (mul_le_of_le_one_left zero_le hγ).trans (mul_le_mul_right (rise H h0 σ) _)
      _ = (q H (S H) + ∑ σ ∈ Finset.univ.erase (S H), q H σ) * V H + (q H (S H) * d H + ∑ σ ∈ Finset.univ.erase (S H), q H σ * if σ = S H then d H else e H σ) := by
          simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, add_mul]; ring
      _ = _ := by rw [Finset.add_sum_erase _ _ (Finset.mem_univ (S H)), hq, one_mul]
  · calc _ ≤ ∑ t ∈ Finset.range N, (γ ^ t * (mean G μ w s (now G w s) t + γ * mean G μ w s (fun H _ => V H) (t + 1)) + mean G μ w s (fun H _ => ∑ i, w H i * b H (s H i)) t) := ?_
      _ = _ := by rw [Finset.sum_add_distrib]; rfl
    refine Finset.sum_le_sum fun t _ => ?_
    have h1 : mean G μ w s (fun H _ => V H) t ≤ mean G μ w s (now G w s) t + γ * mean G μ w s (fun H _ => V H) (t + 1) + mean G μ w s (fun H _ => ∑ i, w H i * b H (s H i)) t := by
      rw [mean_next, ← mean_mul _ (meas_next V), ← mean_add meas_now, ← mean_add (f := fun H θ => now G w s H θ + γ * next G w s V H θ) fun H => (meas_now H).add ((meas_next V H).const_mul _)]
      refine mean_le (mV V) (fun H => ((meas_now H).add ((meas_next V H).const_mul _)).add measurable_const) (fun H h0 => ?_) t
      have := belief_prob h0
      change ∫⁻ _, V H ∂G.belief μ H ≤ ∫⁻ θ, (now G w s H θ + γ * next G w s V H θ + ∑ i, w H i * b H (s H i)) ∂G.belief μ H
      rw [lintegral_add_right _ measurable_const, lintegral_add_left (meas_now H), lintegral_const_mul _ (meas_next V H), mean_now, mean_nxt, lintegral_const, lintegral_const, measure_univ, mul_one, mul_one]
      calc V H = ∑ i, w H i * V H := by rw [← Finset.sum_mul, hw, one_mul]
        _ ≤ ∑ i, w H i * _ := Finset.sum_le_sum fun i _ => mul_le_mul_right (bell H h0 (s H i)) _
        _ = _ := by
            simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum]
            congr 2
            exact Finset.sum_congr rfl fun i _ => mul_left_comm _ _ _
    calc _ ≤ γ ^ t * (_ + mean G μ w s (fun H _ => ∑ i, w H i * b H (s H i)) t) := mul_le_mul_right h1 _
      _ ≤ _ := by rw [mul_add]; exact add_le_add le_rfl (mul_le_of_le_one_left zero_le (pow_le_one₀ zero_le hγ))

/-- `critic_ratio` for a critic with discount `1 - 2 ^ -k` and `N` between `2 ^ k` and `2 ^ (k + 1)`. Critics for other horizons may be wrong at no charge. -/
theorem critic_loss {κ a c : ℝ≥0∞} {N k : ℕ} {d x : Hist J Y → ℝ≥0∞} {e b : Hist J Y → Pl → ℝ≥0∞} (hκ : κ ≠ 0) (hκ' : κ ≠ ∞) (ha : a ≠ 0) (ha' : a ≠ ∞) (h1 : 2 ^ k ≤ N) (h2 : N ≤ 2 * 2 ^ k)
    (hq : ∀ H, ∑ σ, q H σ = 1) (hw : ∀ H, ∑ i, w H i = 1) (hc : c ≠ ∞) (hV : ∀ H, V H ≤ c)
    (share : ∀ H, mass G μ H ≠ 0 → κ * ∑ σ, q H σ * spend G (G.belief μ H) σ ≤ q H (S H) * spend G (G.belief μ H) (S H) + x H)
    (fall : ∀ H, mass G μ H ≠ 0 → a * spend G (G.belief μ H) (S H) + (1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree (S H)).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H + d H)
    (rise : ∀ H, mass G μ H ≠ 0 → ∀ σ, ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H + e H σ)
    (bell : ∀ H, mass G μ H ≠ 0 → ∀ σ, V H ≤ spend G (G.belief μ H) σ + (1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H + b H σ) :
    ∫⁻ θ, G.loss q (fun _ σ => σ) N [] θ ∂μ ≤ (a * κ)⁻¹ * (6 * ∫⁻ θ, G.loss w s N [] θ ∂μ + (6 * bill G μ w s b N + 3 * bill G μ w s e N) +
      (bill G μ q (fun _ σ => σ) (fun H σ => if σ = S H then d H else e H σ) N + 2 * bill G μ q (fun _ σ => σ) e N + a * bill G μ q (fun _ σ => σ) (fun H _ => x H) N)) := by
  have hr : (1 - ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹) + ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹ = 1 := tsub_add_cancel_of_le (ENNReal.inv_le_one.2 (by exact_mod_cast Nat.one_le_two_pow))
  have h := critic_ratio (S := S) (w := w) (s := s) hq hw hc hV hr (half_pow (by positivity) h1) share fall rise bell
  have hNr : (N : ℝ≥0∞) * ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹ ≤ 2 := by rw [← div_eq_mul_inv]; exact ENNReal.div_le_of_le_mul (by exact_mod_cast h2)
  have h3 : 1 + (N : ℝ≥0∞) * ((2 ^ k : ℕ) : ℝ≥0∞)⁻¹ ≤ 3 := (add_le_add le_rfl hNr).trans (by norm_num)
  have ne1 : a * κ ≠ 0 := mul_ne_zero ha hκ
  have ne2 : a * κ ≠ ∞ := ENNReal.mul_ne_top ha' hκ'
  calc _ = (a * κ)⁻¹ * (a * κ * ∫⁻ θ, G.loss q (fun _ σ => σ) N [] θ ∂μ) := by rw [← mul_assoc, ENNReal.inv_mul_cancel ne1 ne2, one_mul]
    _ ≤ _ := mul_le_mul_right (h.trans (add_le_add (add_le_add (add_le_add (mul_le_mul_left h3 _) le_rfl) (mul_le_mul_left hNr _)) le_rfl)) _
    _ = _ := by congr 1; ring

/-! ### The conditions can be met: the least loss is a critic without error -/

/-- No plan does better than the least discounted loss. -/
lemma least_bell (γ : ℝ≥0∞) (ν : Measure Θ) [IsProbabilityMeasure ν] (hf : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν], least G Set.univ γ ν ≠ ∞) (hγ : γ ≤ 1) (σ : Pl) :
    least G Set.univ γ ν ≤ spend G ν σ + γ * after G (least G Set.univ γ) ν σ := by
  refine ENNReal.le_of_forall_pos_le_add fun ε hε _ => ?_
  have hε' : (ε : ℝ≥0∞) ≠ 0 := by exact_mod_cast hε.ne'
  have ex : ∀ o : J → Option Y, ∃ g : Hist J Y → Pl, mass G ν [o] ≠ 0 → ∫⁻ θ, ever G γ g θ ∂G.belief ν [o] ≤ least G Set.univ γ (G.belief ν [o]) + ε := fun o => by
    by_cases h0 : mass G ν [o] = 0
    · exact ⟨fun _ => σ, fun h => absurd h0 h⟩
    · have := belief_prob h0
      have h1 : least G Set.univ γ (G.belief ν [o]) < least G Set.univ γ (G.belief ν [o]) + ε := ENNReal.lt_add_right (hf _) hε'
      conv_lhs at h1 => rw [least]
      obtain ⟨g, hg⟩ := iInf_lt_iff.1 h1
      obtain ⟨-, hg⟩ := iInf_lt_iff.1 hg
      exact ⟨g, fun _ => hg.le⟩
  choose g hg using ex
  let h : Hist J Y → Pl := fun H => match H with | [] => σ | o :: H => g o H
  refine (iInf₂_le h (Set.mem_univ _)).trans ?_
  simp only [ever_step h]
  rw [lintegral_add_left (G.cost_meas _), lintegral_const_mul _ (meas_draw fun u => meas_ever _), add_assoc]
  refine add_le_add le_rfl ?_
  have h2 : ∫⁻ θ, ∫⁻ u, ever G γ (fun H => h ((G.tree (h [])).seen u :: H)) θ ∂G.draw θ ∂ν ≤ ∫⁻ θ, ∫⁻ u, (least G Set.univ γ (G.belief ν [(G.tree σ).seen u]) + ε) ∂G.draw θ ∂ν :=
    tower (G := G) ν σ (f := fun o => ever G γ (g o)) (g := fun o _ => least G Set.univ γ (G.belief ν [o]) + ε) (fun _ => meas_ever _) (fun _ => measurable_const) fun o h0 => by
      have := belief_prob h0
      rw [lintegral_const, measure_univ, mul_one]; exact hg o h0
  have h3 : ∫⁻ θ, ∫⁻ u, (least G Set.univ γ (G.belief ν [(G.tree σ).seen u]) + ε) ∂G.draw θ ∂ν = after G (least G Set.univ γ) ν σ + ε := by
    simp only [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one, after]
  rw [h3] at h2
  calc _ ≤ γ * (after G (least G Set.univ γ) ν σ + ε) := mul_le_mul_right h2 _
    _ ≤ _ := by rw [mul_add]; exact add_le_add le_rfl (mul_le_of_le_one_left zero_le hγ)

/-- The least discounted loss, with its own plans, meets the three conditions of `critic_ratio` with `d = e = b = 0`, in every world with bounded loss. -/
theorem exact_errors [Nonempty Pl] {B γ r : ℝ≥0∞} (hB : B ≠ ∞) (hc : ∀ σ θ, G.cost σ θ ≤ B) (hr : γ + r = 1) (h0 : r ≠ 0) : ∃ S : Hist J Y → Pl,
    (∀ H, least G Set.univ γ (G.belief μ H) ≤ B * r⁻¹) ∧ ∀ H, mass G μ H ≠ 0 →
    1 * spend G (G.belief μ H) (S H) + γ * ∫⁻ θ, ∫⁻ u, least G Set.univ γ (G.belief μ (H ++ [(G.tree (S H)).seen u])) ∂G.draw θ ∂G.belief μ H ≤ least G Set.univ γ (G.belief μ H) + 0 ∧
    (∀ σ, ∫⁻ θ, ∫⁻ u, least G Set.univ γ (G.belief μ (H ++ [(G.tree σ).seen u])) ∂G.draw θ ∂G.belief μ H ≤ least G Set.univ γ (G.belief μ H) + 0) ∧
    ∀ σ, least G Set.univ γ (G.belief μ H) ≤ spend G (G.belief μ H) σ + γ * ∫⁻ θ, ∫⁻ u, least G Set.univ γ (G.belief μ (H ++ [(G.tree σ).seen u])) ∂G.draw θ ∂G.belief μ H + 0 := by
  have hγ : γ ≤ 1 := hr ▸ le_self_add
  have top : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν], least G Set.univ γ ν ≤ B * r⁻¹ := fun ν _ => by
    obtain ⟨σ⟩ := ‹Nonempty Pl›
    refine (iInf₂_le (fun _ => σ) (Set.mem_univ _)).trans ((lintegral_mono fun θ => ever_le hc hr h0 _ θ).trans (by simp))
  have fin : ∀ (ν : Measure Θ) [IsProbabilityMeasure ν], least G Set.univ γ ν ≠ ∞ := fun ν _ => ne_top_of_le_ne_top (ENNReal.mul_ne_top hB (ENNReal.inv_ne_top.2 h0)) (top ν)
  have st : ∀ H : Hist J Y, ∃ σ, mass G μ H ≠ 0 → spend G (G.belief μ H) σ + γ * after G (least G Set.univ γ) (G.belief μ H) σ ≤ least G Set.univ γ (G.belief μ H) := fun H => by
    by_cases h : mass G μ H = 0
    · exact ⟨Classical.arbitrary _, fun h' => absurd h h'⟩
    · have := belief_prob h
      obtain ⟨σ, hσ⟩ := least_step (G := G) (𝒢 := Set.univ) (fun _ _ _ => Set.mem_univ _) γ (G.belief μ H)
      exact ⟨σ, fun _ => hσ⟩
  choose S hS using st
  refine ⟨S, fun H => ?_, fun H h => ?_⟩
  · by_cases h : mass G μ H = 0
    · have h1 : μ.withDensity (G.like H) = 0 := by
        rw [← Measure.measure_univ_eq_zero, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]; exact h
      have h2 : G.belief μ H = 0 := by rw [World.belief, h1, smul_zero]
      obtain ⟨σ⟩ := ‹Nonempty Pl›
      rw [h2]
      exact (iInf₂_le (fun _ => σ) (Set.mem_univ _)).trans (by simp)
    · have := belief_prob h; exact top _
  have := belief_prob h
  have e : ∀ σ, ∫⁻ θ, ∫⁻ u, least G Set.univ γ (G.belief μ (H ++ [(G.tree σ).seen u])) ∂G.draw θ ∂G.belief μ H = after G (least G Set.univ γ) (G.belief μ H) σ := fun σ => by
    unfold after; simp only [belief_append μ h]
  simp only [e, one_mul, add_zero]
  exact ⟨hS H h, fun σ => least_info _ σ, fun σ => least_bell γ _ fin hγ σ⟩

omit [IsProbabilityMeasure μ] in
/-- Shares that are equal by the learner's own estimates `est` of the losses, which are off by up to `ε`. -/
lemma learned_shares {κ : ℝ≥0∞} {p l est ε : Pl → ℝ≥0∞} {σ : Pl} (h : κ * ∑ i, p i * est i ≤ p σ * est σ) (h1 : ∀ i, l i ≤ est i + ε i) (h2 : ∀ i, est i ≤ l i + ε i) :
    κ * ∑ i, p i * l i ≤ p σ * l σ + (p σ * ε σ + κ * ∑ i, p i * ε i) := by
  calc _ ≤ κ * ∑ i, p i * (est i + ε i) := mul_le_mul_right (Finset.sum_le_sum fun i _ => mul_le_mul_right (h1 i) _) _
    _ = κ * ∑ i, p i * est i + κ * ∑ i, p i * ε i := by simp only [mul_add, Finset.sum_add_distrib]
    _ ≤ p σ * (l σ + ε σ) + κ * ∑ i, p i * ε i := add_le_add (h.trans (mul_le_mul_right (h2 σ) _)) le_rfl
    _ = _ := by ring

/-! ### What the critic has to read -/

section Memory
variable {Z : Type*} {m : Hist J Y → Z} {v : Z → ℝ≥0∞} {S : Z → Pl} {cost nx : Z → Pl → ℝ≥0∞} {ε η : Hist J Y → Pl → ℝ≥0∞} {γ : ℝ≥0∞}

/-- The memory `m H` stands in for the history. `cost z σ` is the loss that the memory predicts and `nx z σ` the mean it predicts for `v` of the next memory, wrong by at most `ε` and `η`
under the true posterior. If `v` and `S` solve the three conditions in the world of the memory, then on histories they hold up to `ε + γ η`, `η` and `ε + γ η`. -/
theorem memory_errors (h1 : ∀ H, mass G μ H ≠ 0 → ∀ σ, spend G (G.belief μ H) σ ≤ cost (m H) σ + ε H σ ∧ cost (m H) σ ≤ spend G (G.belief μ H) σ + ε H σ)
    (h2 : ∀ H, mass G μ H ≠ 0 → ∀ σ, ∫⁻ θ, ∫⁻ u, v (m (H ++ [(G.tree σ).seen u])) ∂G.draw θ ∂G.belief μ H ≤ nx (m H) σ + η H σ ∧
      nx (m H) σ ≤ ∫⁻ θ, ∫⁻ u, v (m (H ++ [(G.tree σ).seen u])) ∂G.draw θ ∂G.belief μ H + η H σ)
    (fall : ∀ z, cost z (S z) + γ * nx z (S z) ≤ v z) (rise : ∀ z σ, nx z σ ≤ v z) (bell : ∀ z σ, v z ≤ cost z σ + γ * nx z σ) (H : Hist J Y) (h0 : mass G μ H ≠ 0) :
    (1 * spend G (G.belief μ H) (S (m H)) + γ * ∫⁻ θ, ∫⁻ u, v (m (H ++ [(G.tree (S (m H))).seen u])) ∂G.draw θ ∂G.belief μ H ≤ v (m H) + (ε H (S (m H)) + γ * η H (S (m H)))) ∧
    (∀ σ, ∫⁻ θ, ∫⁻ u, v (m (H ++ [(G.tree σ).seen u])) ∂G.draw θ ∂G.belief μ H ≤ v (m H) + η H σ) ∧
    ∀ σ, v (m H) ≤ spend G (G.belief μ H) σ + γ * ∫⁻ θ, ∫⁻ u, v (m (H ++ [(G.tree σ).seen u])) ∂G.draw θ ∂G.belief μ H + (ε H σ + γ * η H σ) := by
  refine ⟨?_, fun σ => (h2 H h0 σ).1.trans (add_le_add (rise _ σ) le_rfl), fun σ => ?_⟩
  · rw [one_mul]
    calc _ ≤ cost (m H) (S (m H)) + ε H (S (m H)) + γ * (nx (m H) (S (m H)) + η H (S (m H))) := add_le_add (h1 H h0 _).1 (mul_le_mul_right (h2 H h0 _).1 _)
      _ = cost (m H) (S (m H)) + γ * nx (m H) (S (m H)) + (ε H (S (m H)) + γ * η H (S (m H))) := by ring
      _ ≤ _ := add_le_add (fall _) le_rfl
  · calc _ ≤ cost (m H) σ + γ * nx (m H) σ := bell _ σ
      _ ≤ spend G (G.belief μ H) σ + ε H σ + γ * (_ + η H σ) := add_le_add (h1 H h0 σ).2 (mul_le_mul_right (h2 H h0 σ).2 _)
      _ = _ := by ring

omit [IsProbabilityMeasure μ] in
/-- A plan that leaves the critic where it was has to be charged in full, up to the discount. -/
lemma still {a : ℝ≥0∞} {d : ℝ≥0∞} {H : Hist J Y} {σ : Pl} (hP : IsProbabilityMeasure (G.belief μ H)) (hs : ∀ u, V (H ++ [(G.tree σ).seen u]) = V H)
    (fall : a * spend G (G.belief μ H) σ + γ * ∫⁻ θ, ∫⁻ u, V (H ++ [(G.tree σ).seen u]) ∂G.draw θ ∂G.belief μ H ≤ V H + d) : a * spend G (G.belief μ H) σ + γ * V H ≤ V H + d := by
  simpa only [hs, lintegral_const, measure_univ, mul_one] using fall
end Memory

end Rule

/-! ### Two cells -/

/-- Dig cell `i`, or bet on the sum of the two cells. A dig costs `c`, a wrong bet 1. A bet shows nothing. -/
noncomputable def cells (c : ℝ≥0∞) : World (Bool × Bool) (Bool ⊕ Bool) Bool (Bool ⊕ Bool) :=
  tries (fun j => Kernel.deterministic (fun θ : Bool × Bool => match j with | .inl i => if i then θ.2 else θ.1 | .inr _ => false) (measurable_of_countable _)) id
    (fun σ θ => match σ with | .inl _ => c | .inr b => if b = xor θ.1 θ.2 then 0 else 1) fun _ => measurable_of_countable _

/-- All four worlds are equally likely. -/
noncomputable def fair : Measure (Bool × Bool) := (4 : ℝ≥0∞)⁻¹ • ∑ θ, Measure.dirac θ

lemma mean_fair (f : Bool × Bool → ℝ≥0∞) : ∫⁻ θ, f θ ∂fair = 4⁻¹ * (f (true, true) + f (true, false) + (f (false, true) + f (false, false))) := by
  rw [fair, lintegral_smul_measure, lintegral_finsetSum_measure]; simp [Fintype.sum_prod_type]

instance : IsProbabilityMeasure fair := ⟨by
  have := mean_fair fun _ => 1
  rw [lintegral_one] at this; rw [this]
  norm_num
  exact ENNReal.inv_mul_cancel (by norm_num) (by norm_num)⟩

/-- **The first dig changes what is known, but not the expected loss of any plan.** So a critic that reads only the expected losses stays where it was. -/
theorem cells_silent (c : ℝ≥0∞) (i : Bool) (u : Bool ⊕ Bool → Bool) (σ : Bool ⊕ Bool) :
    spend (cells c) ((cells c).belief fair [((cells c).tree (.inl i)).seen u]) σ = spend (cells c) fair σ := by
  have hl : ∀ θ, (cells c).like [((cells c).tree (.inl i)).seen u] θ = if (if i then θ.2 else θ.1) = u (.inl i) then 1 else 0 := fun θ => by
    have h : ∀ j, (cells c).lik j θ = Measure.dirac (match j with | .inl i => if i then θ.2 else θ.1 | .inr _ => false) := fun j => Kernel.deterministic_apply (measurable_of_countable _) θ
    have hv : ((cells c).tree (.inl i)).visit u = {.inl i} := rfl
    simp only [World.like, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
    rw [Finset.prod_eq_single (Sum.inl i)]
    · rw [Tree.seen_mem (by rw [hv]; simp)]
      simp only [Option.elim, h]
      rw [Measure.dirac_apply]; simp [Set.indicator]
    · intro j _ hj
      rw [Tree.seen_not (by rw [hv]; simpa using hj)]; rfl
    · simp
  have half : (4 : ℝ≥0∞)⁻¹ * 2 = 2⁻¹ := by
    rw [show (4 : ℝ≥0∞) = 2 * 2 by norm_num, ENNReal.mul_inv (by norm_num) (by norm_num), mul_assoc, ENNReal.inv_mul_cancel (by norm_num) (by norm_num), mul_one]
  have hm : mass (cells c) fair [((cells c).tree (.inl i)).seen u] = 2⁻¹ := by
    unfold mass
    simp only [hl, mean_fair]
    cases i <;> cases u (.inl _) <;> simp [← half, one_add_one_eq_two]
  have hs : ∀ σ : Bool ⊕ Bool, (cells c).cost σ = match σ with | .inl _ => fun _ => c | .inr b => fun θ => if b = xor θ.1 θ.2 then 0 else 1 := fun σ => by rcases σ with _ | _ <;> rfl
  unfold spend
  rw [belief_lintegral _ ((cells c).cost_meas σ), ← mass, hm, inv_inv]
  simp only [hl, mean_fair, hs]
  have h2 : (2 : ℝ≥0∞) * 4⁻¹ = 2⁻¹ := by rw [mul_comm, half]
  rw [← mul_assoc, h2]
  rcases σ with j | b
  · have h4 : c + c + (c + c) = 2 * (c + c) := by ring
    rw [h4, ← mul_assoc, half]
    cases i <;> cases u (.inl _) <;> simp
  · cases i <;> cases u (.inl _) <;> cases b <;> simp [half, one_add_one_eq_two]

/-- So a dig that such a critic calls for must be charged in full, up to the discount: `d ≥ a c - (1 - γ) V`. The exact critic charges nothing (`exact_errors`). -/
theorem cells_charge (c : ℝ≥0∞) (i : Bool) (v : (Bool ⊕ Bool → ℝ≥0∞) → ℝ≥0∞) {a γ d : ℝ≥0∞}
    (fall : a * spend (cells c) ((cells c).belief fair []) (.inl i) + γ * ∫⁻ θ, ∫⁻ u, v (spend (cells c) ((cells c).belief fair ([] ++ [((cells c).tree (.inl i)).seen u]))) ∂(cells c).draw θ ∂(cells c).belief fair [] ≤
      v (spend (cells c) ((cells c).belief fair [])) + d) :
    a * c + γ * v (spend (cells c) fair) ≤ v (spend (cells c) fair) + d := by
  have h := still (G := cells c) (μ := fair) (V := fun H => v (spend (cells c) ((cells c).belief fair H))) (H := []) (σ := .inl i) (by rw [belief_nil]; infer_instance)
    (fun u => by rw [List.nil_append, belief_nil, funext (cells_silent c i u)]) fall
  rw [belief_nil] at h
  have h1 : spend (cells c) fair (.inl i) = c := by
    unfold spend
    exact (lintegral_const c).trans (by simp)
  rwa [h1] at h

end Bamdp.Target.Critic
#print axioms Bamdp.Target.Critic.life_ratio
#print axioms Bamdp.Target.Critic.critic_ratio
#print axioms Bamdp.Target.Critic.critic_loss
#print axioms Bamdp.Target.Critic.exact_errors
#print axioms Bamdp.Target.Critic.learned_shares
#print axioms Bamdp.Target.Critic.memory_errors
#print axioms Bamdp.Target.Critic.cells_silent
#print axioms Bamdp.Target.Critic.cells_charge
