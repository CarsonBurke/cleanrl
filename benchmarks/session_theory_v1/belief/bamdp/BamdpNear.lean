import BamdpTarget

/-!
# The target rule with plans and predictions that are only nearly right

`BamdpTarget` draws a target `j` and plays the plan with the least price, expected loss / chance of a visit to `j`. A learner has neither the best plan nor exact losses. Here: what that costs.
`ρ`: how far the draw is from equal shares of expected loss. `r`: most targets one plan can visit. Loss is over `N` episodes, averaged over the prior, against any other agent.

`near_ratio`: plans whose price is at most `c` times the least, for the current belief: factor `c ρ r`. It asks for one more thing. After an episode the new plan for `j` must be no worse than
the old one, by the new belief. An agent gets that by keeping the old plan unless the new one is better.
`keepRule_ok`: with prices known to a factor `a` both ways, keep the old plan unless the new estimate is lower by `a²`. That gives what `near_ratio` asks, with `a⁴ c` for `c`.
`known_ratio`: if the chance of a visit is the same in all worlds, `c` times the least is enough and nothing has to be kept.
`share_of_estimate`: draw with chance proportional to 1 / predicted loss, predictions between the loss and `b` times the loss: `ρ = b |J|`. So a factor in the predictions is paid once.
A target whose plan has an infinite expected price needs no share of the draw (`Sharer.share`), as in `BamdpTarget`.
`learned_ratio`: predictions off by up to `e` per episode, either way. Draw `j` with chance proportional to 1 / (prediction + 2 e) and judge plans by (loss + `e`) / chance of a visit.
The loss is at most `3 c |J| r` (loss of the other agent + `N e`).
`predicted_ratio`: if the chance of a visit is the same in all worlds, plans and draw both come from the predictions, one per plan, and nothing has to be kept: `9 c |J| r` (loss of the other agent + `N e`).
Both hold for every draw with the shares stated, not just for one.
`error_costs`: some cost `N e` is unavoidable. Two worlds with the same predictions, each right to `e`: every agent loses `N e` in one of them, where some agent loses 0. The world meets what
`learned_ratio` asks, with `c = 1` and plans that never change (`twins_near`). The factor in front of `N e` is real for the rule of
`learned_ratio` (`tax_needed` in `BamdpPlanSearch`); a small change of the rule removes it (`BamdpNearSplit`).

Why keep a plan. The proof charges the wait for a visit to `j` to the price of the plan in use. If a plan is replaced by one that is worse by `c` after every miss, these factors could
multiply. Whether they do is open: I have neither a proof without `keep` nor an example. In random two-step worlds with 2 and 4 episodes, taking the worst plan within `c` anew at every memory, a search
found at most 13.9 for `c = 2` and 23.9 for `c = 4`, against 6.0 to 6.8 for `c = 1` (`ratio_inexact.py`). So 13.9 is a little more than twice 6.0.

Assumed: finitely many targets, countably many outcomes, any world class as in `BamdpTarget`; for `known_ratio` and `predicted_ratio` finitely many plans. `near` and `keep` are stated for expected prices under the
exact belief, also in `learned_ratio`, where only the draw uses the predictions. The rule may read the history, since a kept plan depends on it. The rule needs `e`.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
set_option linter.deprecated false
namespace Bamdp
namespace Target

variable {Θ J Y Pl I : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I]
  {G : World Θ J Y Pl} {μ : Measure Θ}

/-! ### A price list that need not be exact -/

section Main
variable {N : ℕ} {h : Hist J Y → Pl} {c : J → ℕ} {b : J} {p : Hist J Y → J → ℝ≥0∞} {s : Hist J Y → J → Pl} {ρ κ : ℝ≥0∞} {K : Hist J Y → J → Θ → ℝ≥0∞}
  {clock : Finset J} {z : Tape J Y N} {H : Hist J Y}

/-- What the rule still owes at the counts `c`: the listed price `K` of the open visit, and `κ` times the prices of the competitor's later ones. -/
noncomputable def owed' (G : World Θ J Y Pl) (h : Hist J Y → Pl) (K : Hist J Y → J → Θ → ℝ≥0∞) (κ : ℝ≥0∞) (H : Hist J Y) (b : J) (c : J → ℕ) (z : Tape J Y N) (θ : Θ) : ℝ≥0∞ :=
  K H b θ + κ * ∫⁻ y, rest G h N 0 [] (splice c z y) c θ ∂law G N θ

variable (hKm : ∀ H j, Measurable (K H j))
  (hcov : ∀ H j, ∫⁻ θ, G.like H θ * (G.cost (s H j) θ + (1 - G.reach (s H j) j θ) * K H j θ) ∂μ ≤ ∫⁻ θ, G.like H θ * K H j θ ∂μ)
  (hkeep : ∀ H i u j, j ∉ (G.tree (s H i)).visit u → ∫⁻ θ, G.like (H ++ [(G.tree (s H i)).seen u]) θ * K (H ++ [(G.tree (s H i)).seen u]) j θ ∂μ ≤
    ∫⁻ θ, G.like (H ++ [(G.tree (s H i)).seen u]) θ * K H j θ ∂μ)
  (hopen : ∀ H σ j, ∫⁻ θ, G.like H θ * K H j θ ∂μ ≤ ∫⁻ θ, G.like H θ * (κ * price G σ j θ) ∂μ)
  (hρ : ρ ≠ 0) (hshare : ∀ H j, ∫⁻ θ, G.like H θ * K H j θ ∂μ ≠ ∞ →
    ∑ i, p H i * ∫⁻ θ, G.like H θ * G.cost (s H i) θ ∂μ ≤ ρ * (p H j * ∫⁻ θ, G.like H θ * G.cost (s H j) θ ∂μ))
  (hp : ∀ H, ∑ i, p H i = 1) (hk : Clock G clock)

include hKm hkeep hopen in
/-- After an episode, what is owed at the new counts is covered by what was owed before. -/
lemma owed_le' {σ₀ σ' : Pl} {b' : J} (hb : ahead G h N 0 [] z c = some (σ₀, b)) (H : Hist J Y) (i : J) (u : J → Y) (H' : Hist J Y) (hH : H' = H ++ [(G.tree (s H i)).seen u]) (t : Tree J Y) (ht : t = G.tree (s H i))
    (hb' : ahead G h N 0 [] (put c z u) (adv t c u) = some (σ', b')) :
    ∫⁻ θ, G.like H' θ * owed' G h K κ H' b' (adv t c u) (put c z u) θ ∂μ ≤
      ∫⁻ θ, G.like H' θ * ((if b ∈ t.visit u then 0 else K H b θ) + κ * ∫⁻ y, rest G h N 0 [] (splice (adv t c u) (put c z u) y) c θ ∂law G N θ) ∂μ := by
  have hc := le_adv t c u
  have hA : ∀ y, ahead G h N 0 [] (splice (adv t c u) (put c z u) y) c = some (σ₀, b) := fun y => by
    rw [← hb]; exact (ahead_congr (fun p hp => (agree_put c z u p hp).trans ((agree_splice _ _ y).mono hc p hp)) N 0 []).symm
  have hA' : ∀ y, ahead G h N 0 [] (splice (adv t c u) (put c z u) y) (adv t c u) = some (σ', b') := fun y => by
    rw [← hb']; exact (ahead_congr (agree_splice _ _ y) N 0 []).symm
  have mR : ∀ c', Measurable fun θ => κ * ∫⁻ y, rest G h N 0 [] (splice (adv t c u) (put c z u) y) c' θ ∂law G N θ :=
    fun c' => (meas_law fun y => meas_rest N 0 []).const_mul _
  by_cases hV : b ∈ t.visit u
  · have h1 : ∫⁻ θ, G.like H' θ * owed' G h K κ H' b' (adv t c u) (put c z u) θ ∂μ ≤ ∫⁻ θ, G.like H' θ * (κ * price G σ' b' θ +
        κ * ∫⁻ y, rest G h N 0 [] (splice (adv t c u) (put c z u) y) (adv t c u) θ ∂law G N θ) ∂μ := by
      simp only [owed', mul_add]
      rw [lintegral_add_left (like_mul H' (hKm _ _)), lintegral_add_left (like_mul H' ((meas_price G _ _).const_mul _))]
      exact add_le_add (hopen H' σ' b') le_rfl
    refine h1.trans (lintegral_mono fun θ => mul_le_mul_right ?_ _)
    rw [if_pos hV, zero_add, ← mul_add]
    refine mul_le_mul_right ?_ _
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
    simp only [owed', mul_add, if_neg hV]
    rw [lintegral_add_left (like_mul H' (hKm _ _)), lintegral_add_left (like_mul H' (hKm _ _))]
    refine add_le_add ?_ (lintegral_mono fun θ => mul_le_mul_right (mul_le_mul_right (lintegral_mono fun y => (ahead_stay hc hcb N 0 [] (hA y)).2 θ) _) _)
    subst hH; exact hkeep H i u b' (by rwa [← ht])

include hKm hcov hkeep hopen hρ hshare hp hk in
/-- The rule's loss from the counts `c` on, against what it owes there. -/
lemma loss_le_owed' : ∀ n (c : J → ℕ) (z : Tape J Y N) (H : Hist J Y) (σ₀ : Pl) (b : J), (∀ j, c j + n ≤ N) → ∑ j ∈ clock, c j + n ≤ N →
    ahead G h N 0 [] z c = some (σ₀, b) →
    ∫⁻ θ, G.like H θ * G.loss p s n H θ ∂μ ≤ ρ * ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ := by
  intro n
  induction n with
  | zero => intro c z H σ₀ b _ _ _; simp [World.loss, World.total]
  | succ n ih =>
    intro c z H σ₀ b hc hC hb
    by_cases ht : ∫⁻ θ, G.like H θ * K H b θ ∂μ = ∞
    · have h0 : ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ = ∞ :=
        top_unique (ht.symm.le.trans (lintegral_mono fun θ => mul_le_mul_right (le_add_of_nonneg_right zero_le) _))
      rw [h0, ENNReal.mul_top hρ]; exact le_top
    set D : J → (J → Y) → Θ → ℝ≥0∞ := fun i u θ => (if b ∈ (G.tree (s H i)).visit u then 0 else K H b θ) +
      κ * ∫⁻ y, rest G h N 0 [] (splice (adv (G.tree (s H i)) c u) (put c z u) y) c θ ∂law G N θ with hD
    have mD : ∀ i u, Measurable (D i u) := fun i u => Measurable.add (by split_ifs; exacts [measurable_const, hKm _ _]) ((meas_law fun y => meas_rest N 0 []).const_mul _)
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
          exact (ih _ _ _ σ' b' h3 h2 hb').trans (mul_le_mul_right (owed_le' hKm hkeep hopen hb H i u _ rfl _ rfl hb') _)
    have h4 : ∀ i, (if i = b then ∫⁻ θ, G.like H θ * G.cost (s H b) θ ∂μ else 0) + ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ ≤
        ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ := fun i => by
      have e : ∀ θ, ∫⁻ u, D i u θ ∂G.draw θ = (1 - G.reach (s H i) b θ) * K H b θ + κ * ∫⁻ y, rest G h N 0 [] (splice c z y) c θ ∂law G N θ := fun θ => by
        rw [hD, lintegral_add_left Measurable.of_discrete, skip, lintegral_const_mul _ Measurable.of_discrete, resample G θ hcN (G.tree (s H i)) z fun y => rest G h N 0 [] y c θ]
      have m0 : Measurable fun θ => G.like H θ * ((1 - G.reach (s H i) b θ) * K H b θ) := like_mul H ((measurable_const.sub (meas_reach _ _)).mul (hKm _ _))
      simp only [e, owed', mul_add]
      rw [lintegral_add_left m0, lintegral_add_left (like_mul H (hKm _ _)), ← add_assoc]
      refine add_le_add ?_ le_rfl
      split_ifs with hi
      · subst hi
        rw [← lintegral_add_left (like_mul H (G.cost_meas _))]
        simp only [← mul_add]
        exact hcov H i
      · rw [zero_add]
        exact lintegral_mono fun θ => mul_le_mul_right (mul_le_of_le_one_left zero_le tsub_le_self) _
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
      _ ≤ ρ * ∑ i, p H i * ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ := mul_le_mul_right (Finset.sum_le_sum fun i _ => mul_le_mul_right (h4 i) _) _
      _ = _ := by rw [← Finset.sum_mul, hp, one_mul]

include hKm hcov hkeep hopen hρ hshare hp hk in
/-- Against a competitor that draws no lots. -/
theorem loss_le_plain' {r : ℕ} (hr : ∀ σ, (span G σ).card ≤ r) (n : ℕ) :
    ∫⁻ θ, G.loss p s n [] θ ∂μ ≤ κ * ρ * r * ∫⁻ θ, G.loss (fun _ (_ : Unit) => 1) (fun H _ => h H) n [] θ ∂μ := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [World.loss, World.total]
  let z : Tape J Y n := fun _ => default
  have hl : ∀ θ, G.like [] θ = 1 := fun θ => rfl
  obtain ⟨⟨σ₀, b⟩, hb⟩ := exists_ahead (G := G) (h := h) (y := z) (c := 0) hk n 0 [] (fun _ => le_rfl) (by simpa using hn)
  have h1 := loss_le_owed' (N := n) hKm hcov hkeep hopen hρ hshare hp hk n 0 z [] σ₀ b (by simp) (by simp) hb
  simp only [hl, one_mul] at h1
  rw [mul_assoc, mul_comm κ, mul_assoc]
  refine h1.trans (mul_le_mul_right ?_ _)
  have hA : ∀ y, ahead G h n 0 [] (splice 0 z y) 0 = some (σ₀, b) := fun y => by rw [← hb]; exact (ahead_congr (agree_splice _ _ y) n 0 []).symm
  have h2 : ∫⁻ θ, owed' G h K κ [] b 0 z θ ∂μ ≤ κ * ∫⁻ θ, ∫⁻ y, due G h n 0 [] (splice 0 z y) 0 θ ∂law G n θ ∂μ := by
    have h3 := hopen [] σ₀ b
    simp only [hl, one_mul] at h3
    have e : ∀ θ, ∫⁻ y, due G h n 0 [] (splice 0 z y) 0 θ ∂law G n θ = price G σ₀ b θ + ∫⁻ y, rest G h n 0 [] (splice 0 z y) 0 θ ∂law G n θ := fun θ => by
      rw [lintegral_congr fun y => due_eq θ n 0 [] (hA y), lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one]
    simp only [e, owed']
    rw [lintegral_add_left (hKm _ _), lintegral_add_left (meas_price G _ _), mul_add]
    refine add_le_add (h3.trans (le_of_eq (lintegral_const_mul _ (meas_price G _ _)))) (le_of_eq (lintegral_const_mul _ (meas_law fun y => meas_rest n 0 [])))
  refine h2.trans (mul_le_mul_right ?_ _)
  rw [← lintegral_const_mul _ (meas_loss n [])]
  refine lintegral_mono fun θ => ?_
  rw [due_total θ (fun _ _ => 1) (fun _ _ => rfl) n 0 [] z (by simp)]
  refine total_le θ (fun σ => ?_) n []
  rw [lintegral_const, measure_univ, mul_one]
  exact (prices_le σ θ).trans (mul_le_mul_left (by exact_mod_cast hr σ) _)

end Main

/-! ### Rules with inexact plans and inexact predicted losses -/

section Rules
variable [IsProbabilityMeasure μ] {clock : Finset J} {r : ℕ} {c ρ : ℝ≥0∞}

/-- What the agent expects of `f`, a function of the world, after history `H`. -/
noncomputable def expect (G : World Θ J Y Pl) (μ : Measure Θ) (H : Hist J Y) (f : Θ → ℝ≥0∞) : ℝ≥0∞ := ∫⁻ θ, f θ ∂G.belief μ H

lemma expect_like {H : Hist J Y} {f g : Θ → ℝ≥0∞} (hf : Measurable f) (hg : Measurable g) (h : IsProbabilityMeasure (G.belief μ H) → expect G μ H f ≤ expect G μ H g) :
    ∫⁻ θ, G.like H θ * f θ ∂μ ≤ ∫⁻ θ, G.like H θ * g θ ∂μ := of_belief H hf hg h

lemma expect_sum {H : Hist J Y} (a : J → ℝ≥0∞) (σ : J → Pl) : expect G μ H (fun θ => ∑ i, a i * G.cost (σ i) θ) = ∑ i, a i * expect G μ H (G.cost (σ i)) := by
  unfold expect
  rw [lintegral_finsetSum _ fun i _ => (G.cost_meas _).const_mul _]
  exact Finset.sum_congr rfl fun i _ => lintegral_const_mul _ (G.cost_meas _)

/-- An agent that draws target `j` with chance `p H j` after history `H` and then follows plan `s H j`. `share`: the expected loss of a draw is at most `ρ` times the part that target
`j` carries, for every `j` whose plan has a finite expected price. The others need no share. -/
structure Sharer (G : World Θ J Y Pl) (μ : Measure Θ) (ρ : ℝ≥0∞) where
  p : Hist J Y → J → ℝ≥0∞
  s : Hist J Y → J → Pl
  pos : ρ ≠ 0
  sum : ∀ H, ∑ i, p H i = 1
  share : ∀ H j, expect G μ H (price G (s H j) j) ≠ ∞ → ∑ i, p H i * expect G μ H (G.cost (s H i)) ≤ ρ * (p H j * expect G μ H (G.cost (s H j)))

noncomputable def Sharer.loss (D : Sharer G μ ρ) : ℕ → Hist J Y → Θ → ℝ≥0∞ := G.loss D.p D.s

lemma Sharer.share' (D : Sharer G μ ρ) (H : Hist J Y) (j : J) (ht : IsProbabilityMeasure (G.belief μ H) → expect G μ H (price G (D.s H j) j) ≠ ∞) :
    ∑ i, D.p H i * ∫⁻ θ, G.like H θ * G.cost (D.s H i) θ ∂μ ≤ ρ * (D.p H j * ∫⁻ θ, G.like H θ * G.cost (D.s H j) θ ∂μ) := by
  have m : ∀ i, Measurable fun θ => G.like H θ * G.cost (D.s H i) θ := fun i => like_mul H (G.cost_meas _)
  have h2 := expect_like (G := G) (μ := μ) (H := H) (f := fun θ => ∑ i, D.p H i * G.cost (D.s H i) θ) (g := fun θ => ∑ i, (if i = j then ρ * D.p H j else 0) * G.cost (D.s H i) θ)
    (Finset.measurable_sum _ fun i _ => (G.cost_meas _).const_mul _) (Finset.measurable_sum _ fun i _ => (G.cost_meas _).const_mul _) (fun hP => by
      rw [expect_sum, expect_sum]
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true]
      rw [mul_assoc]; exact D.share H j (ht hP))
  have e : ∀ a : J → ℝ≥0∞, ∫⁻ θ, G.like H θ * ∑ i, a i * G.cost (D.s H i) θ ∂μ = ∑ i, a i * ∫⁻ θ, G.like H θ * G.cost (D.s H i) θ ∂μ := fun a => by
    simp only [Finset.mul_sum, mul_left_comm (G.like H _)]
    rw [lintegral_finsetSum _ fun i _ => (m i).const_mul _]
    exact Finset.sum_congr rfl fun i _ => lintegral_const_mul _ (m i)
  rw [e, e] at h2
  simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true] at h2
  rwa [mul_assoc] at h2

variable {w : Hist J Y → I → ℝ≥0∞} {t : Hist J Y → I → Pl}

/-- **Plans within a factor `c` of the best, kept unless the new one is no worse.** `near`: the plan for `j` costs at most `c` times the least per chance of a visit.
`keep`: after an episode, the plan for `j` is, by what is then believed, no worse than the one before. The loss is at most `c ρ r` times that of any other agent. -/
theorem near_ratio (D : Sharer G μ ρ) (near : ∀ H σ j, expect G μ H (price G (D.s H j) j) ≤ c * expect G μ H (price G σ j))
    (keep : ∀ H o j, expect G μ (H ++ [o]) (price G (D.s (H ++ [o]) j) j) ≤ expect G μ (H ++ [o]) (price G (D.s H j) j))
    (hk : Clock G clock) (hr : ∀ σ, (span G σ).card ≤ r) (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) :
    ∫⁻ θ, D.loss N [] θ ∂μ ≤ c * ρ * r * ∫⁻ θ, G.loss w t N [] θ ∂μ := by
  obtain ⟨h, hh⟩ := exists_plain (G := G) (μ := μ) (s := t) hw N
  refine (loss_le_plain' (K := fun H j => price G (D.s H j) j) (h := h) (fun H j => meas_price G _ _) (fun H j => lintegral_mono fun θ => mul_le_mul_right (cover _ _ θ) _)
    (fun H i u j _ => expect_like (meas_price G _ _) (meas_price G _ _) fun _ => keep H _ j) (fun H σ j => ?_) D.pos
    (fun H j ht => D.share' H j fun hP => belief_ne_top hP (meas_price G _ _) ht) D.sum hk hr N).trans (mul_le_mul_right hh _)
  refine expect_like (meas_price G _ _) ((meas_price G _ _).const_mul _) fun _ => (near H σ j).trans (le_of_eq ?_)
  exact (lintegral_const_mul _ (meas_price G _ _)).symm

/-- **Known moves.** If the chance that a plan visits a target does not depend on the world, plans within a factor `c` of the best are enough: they may
change after every episode, for better or worse within that factor. -/
theorem known_ratio [Finite Pl] [Nonempty Pl] (D : Sharer G μ ρ) (near : ∀ H σ j, expect G μ H (price G (D.s H j) j) ≤ c * expect G μ H (price G σ j))
    {R : Pl → J → ℝ≥0∞} (hR : ∀ σ j θ, G.reach σ j θ = R σ j)
    (hk : Clock G clock) (hr : ∀ σ, (span G σ).card ≤ r) (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) :
    ∫⁻ θ, D.loss N [] θ ∂μ ≤ c * ρ * r * ∫⁻ θ, G.loss w t N [] θ ∂μ := by
  obtain ⟨h, hh⟩ := exists_plain (G := G) (μ := μ) (s := t) hw N
  choose b hb using fun (H : Hist J Y) (j : J) => Finite.exists_min fun σ : Pl => ∫⁻ θ, G.like H θ * price G σ j θ ∂μ
  have hn : ∀ H σ j, ∫⁻ θ, G.like H θ * price G (D.s H j) j θ ∂μ ≤ c * ∫⁻ θ, G.like H θ * price G σ j θ ∂μ := fun H σ j => by
    have h1 := expect_like (g := fun θ => c * price G σ j θ) (meas_price G _ _) ((meas_price G _ _).const_mul _) (fun _ => (near H σ j).trans (le_of_eq (lintegral_const_mul _ (meas_price G _ _)).symm))
    refine h1.trans (le_of_eq ?_)
    rw [← lintegral_const_mul _ (like_mul H (meas_price G _ _))]
    exact lintegral_congr fun θ => mul_left_comm _ _ _
  refine (loss_le_plain' (K := fun H j θ => c * price G (b H j) j θ) (h := h) (fun H j => (meas_price G _ _).const_mul _) (fun H j => ?_)
    (fun H i u j _ => ?_) (fun H σ j => ?_) D.pos (fun H j ht => D.share' H j fun hP => ne_top_of_le_ne_top (belief_ne_top hP ((meas_price G _ _).const_mul _) ht) ?_) D.sum hk hr N).trans (mul_le_mul_right hh _)
  · have e : ∀ a : ℝ≥0∞, ∫⁻ θ, G.like H θ * (a * (c * price G (b H j) j θ)) ∂μ = a * (c * ∫⁻ θ, G.like H θ * price G (b H j) j θ ∂μ) := fun a => by
      rw [← lintegral_const_mul _ (like_mul H (meas_price G _ _)), ← lintegral_const_mul _ ((like_mul H (meas_price G _ _)).const_mul _)]
      exact lintegral_congr fun θ => by ring
    set q := D.s H j
    set m := c * ∫⁻ θ, G.like H θ * price G (b H j) j θ ∂μ
    have e1 : ∫⁻ θ, G.like H θ * (c * price G (b H j) j θ) ∂μ = m := by simpa only [one_mul] using e 1
    have e2 : ∫⁻ θ, G.like H θ * (G.cost q θ + (1 - G.reach q j θ) * (c * price G (b H j) j θ)) ∂μ = ∫⁻ θ, G.like H θ * G.cost q θ ∂μ + (1 - R q j) * m := by
      simp only [mul_add, hR]
      rw [lintegral_add_left (like_mul H (G.cost_meas _)), e]
    rw [e1, e2]
    by_cases hm : m = ∞
    · rw [hm]; exact le_top
    have h2 : ∫⁻ θ, G.like H θ * price G q j θ ∂μ ≤ m := hn H (b H j) j
    have hne : Nonempty Θ := by
      by_contra hne; rw [not_nonempty_iff] at hne
      exact IsProbabilityMeasure.ne_zero μ (Measure.eq_zero_of_isEmpty μ)
    have hR1 : R q j ≤ 1 := by obtain ⟨θ⟩ := hne; rw [← hR q j θ]; exact prob_le_one
    have h1 : ∫⁻ θ, G.like H θ * G.cost q θ ∂μ ≤ R q j * m := by
      by_cases h0 : R q j = 0
      · have h3 := ae_lt_top (like_mul H (meas_price G q j)) (h2.trans_lt (lt_top_iff_ne_top.2 hm)).ne
        rw [h0, zero_mul, nonpos_iff_eq_zero, lintegral_eq_zero_iff (like_mul H (G.cost_meas _))]
        filter_upwards [h3] with θ hθ
        by_contra h4
        obtain ⟨h5, h6⟩ := mul_ne_zero_iff.1 h4
        rw [price, hR, h0, ENNReal.div_zero h6, ENNReal.mul_top h5] at hθ
        exact lt_irrefl _ hθ
      · calc _ = R q j * ∫⁻ θ, G.like H θ * price G q j θ ∂μ := by
              rw [← lintegral_const_mul _ (like_mul H (meas_price G _ _))]
              refine lintegral_congr fun θ => ?_
              rw [mul_left_comm, price, hR, ENNReal.mul_div_cancel h0 (hR1.trans_lt ENNReal.one_lt_top).ne]
          _ ≤ _ := mul_le_mul_right h2 _
    calc _ ≤ R q j * m + (1 - R q j) * m := add_le_add h1 le_rfl
      _ = m := by rw [← add_mul, add_tsub_cancel_of_le hR1, one_mul]
  · have e : ∀ σ, ∫⁻ θ, G.like (H ++ [(G.tree (D.s H i)).seen u]) θ * (c * price G σ j θ) ∂μ = c * ∫⁻ θ, G.like (H ++ [(G.tree (D.s H i)).seen u]) θ * price G σ j θ ∂μ := fun σ => by
      rw [← lintegral_const_mul _ (like_mul _ (meas_price G _ _))]; exact lintegral_congr fun θ => mul_left_comm _ _ _
    rw [e, e]; exact mul_le_mul_right (hb _ j _) _
  · have e : ∀ σ, ∫⁻ θ, G.like H θ * (c * price G σ j θ) ∂μ = c * ∫⁻ θ, G.like H θ * price G σ j θ ∂μ := fun σ => by
      rw [← lintegral_const_mul _ (like_mul _ (meas_price G _ _))]; exact lintegral_congr fun θ => mul_left_comm _ _ _
    rw [e, e]; exact mul_le_mul_right (hb _ j _) _
  · exact (near H (b H j) j).trans (le_of_eq (lintegral_const_mul _ (meas_price G _ _)).symm)

/-! ### Building such a rule from estimates -/

/-- Keep the old plan unless the estimate of the new one is lower by a factor `a ^ 2`. `q H j`: plan proposed for `j` after `H`. `P H σ j`: estimated price. -/
noncomputable def keepRule (a : ℝ≥0∞) (P : Hist J Y → Pl → J → ℝ≥0∞) (q : Hist J Y → J → Pl) (H : Hist J Y) : J → Pl :=
  H.reverseRecOn (motive := fun _ => J → Pl) (q []) fun H o s j => if a ^ 2 * P (H ++ [o]) (q (H ++ [o]) j) j ≤ P (H ++ [o]) (s j) j then q (H ++ [o]) j else s j

lemma belief_or (H : Hist J Y) : IsProbabilityMeasure (G.belief μ H) ∨ G.belief μ H = 0 := by
  by_cases h0 : ∫⁻ θ, G.like H θ ∂μ = 0
  · right
    rw [World.belief, withDensity_eq_zero_iff (meas_like H).aemeasurable |>.2 ((lintegral_eq_zero_iff (meas_like H)).1 h0), smul_zero]
  · left
    have ht : ∫⁻ θ, G.like H θ ∂μ ≠ ∞ := ((lintegral_mono fun θ => like_le (G := G) H θ).trans_lt (by simp)).ne
    refine ⟨?_⟩
    have := belief_lintegral (G := G) (μ := μ) H (f := fun _ => 1) measurable_const
    simp only [lintegral_const, one_mul, mul_one] at this
    rw [this, ENNReal.inv_mul_cancel h0 ht]

/-- If estimates are within a factor `a` of the truth both ways after every possible history, and each proposed plan is within a factor `c` of the best, then the kept plans never get worse and are
within a factor `a ^ 4 c` of the best. -/
theorem keepRule_ok {a : ℝ≥0∞} (ha : 1 ≤ a) (hat : a ≠ ∞) {P : Hist J Y → Pl → J → ℝ≥0∞} {q : Hist J Y → J → Pl}
    (h1 : ∀ H σ j, IsProbabilityMeasure (G.belief μ H) → expect G μ H (price G σ j) ≤ a * P H σ j)
    (h2 : ∀ H σ j, IsProbabilityMeasure (G.belief μ H) → P H σ j ≤ a * expect G μ H (price G σ j))
    (hq : ∀ H σ j, expect G μ H (price G (q H j) j) ≤ c * expect G μ H (price G σ j)) :
    (∀ H o j, expect G μ (H ++ [o]) (price G (keepRule a P q (H ++ [o]) j) j) ≤ expect G μ (H ++ [o]) (price G (keepRule a P q H j) j)) ∧
      ∀ H σ j, expect G μ H (price G (keepRule a P q H j) j) ≤ a ^ 4 * c * expect G μ H (price G σ j) := by
  have ha0 : a ≠ 0 := (zero_lt_one.trans_le ha).ne'
  have hs : ∀ H o j, keepRule a P q (H ++ [o]) j =
      if a ^ 2 * P (H ++ [o]) (q (H ++ [o]) j) j ≤ P (H ++ [o]) (keepRule a P q H j) j then q (H ++ [o]) j else keepRule a P q H j := fun H o j => by
    simp only [keepRule, List.reverseRecOn_concat]; rfl
  have z : ∀ H, G.belief μ H = 0 → ∀ f, expect G μ H f = 0 := fun H h f => by rw [expect, h, lintegral_zero_measure]
  refine ⟨fun H o j => ?_, fun H σ j => ?_⟩
  · rcases belief_or (G := G) (μ := μ) (H ++ [o]) with hP | h0
    swap
    · rw [z _ h0, z _ h0]
    rw [hs]; split_ifs with h
    · refine (ENNReal.mul_le_mul_iff_right ha0 hat).1 ?_
      calc _ ≤ a * (a * P (H ++ [o]) (q (H ++ [o]) j) j) := mul_le_mul_right (h1 _ _ _ hP) _
        _ = a ^ 2 * P (H ++ [o]) (q (H ++ [o]) j) j := by ring
        _ ≤ _ := h.trans (h2 _ _ _ hP)
    · exact le_rfl
  · rcases belief_or (G := G) (μ := μ) H with hP | h0
    swap
    · rw [z _ h0]; exact zero_le
    have h5 : expect G μ H (price G (q H j) j) ≤ a ^ 4 * c * expect G μ H (price G σ j) := by
      rw [mul_assoc]; exact (hq H σ j).trans (le_mul_of_one_le_left zero_le (one_le_pow₀ ha))
    induction H using List.reverseRecOn with
    | nil => simpa [keepRule] using h5
    | append_singleton H o _ =>
      rw [hs]; split_ifs with h
      · exact h5
      · calc _ ≤ a * P (H ++ [o]) (keepRule a P q H j) j := h1 _ _ _ hP
          _ ≤ a * (a ^ 2 * (a * expect G μ (H ++ [o]) (price G (q (H ++ [o]) j) j))) :=
              mul_le_mul_right ((not_le.1 h).le.trans (mul_le_mul_right (h2 _ _ _ hP) _)) _
          _ = a ^ 4 * expect G μ (H ++ [o]) (price G (q (H ++ [o]) j) j) := by ring
          _ ≤ a ^ 4 * (c * expect G μ (H ++ [o]) (price G σ j)) := mul_le_mul_right (hq _ _ _) _
          _ = _ := by ring

/-- Chances proportional to `1 / l'`, where `l'` is within a factor `b` of `l`, share `l` evenly up to that factor. -/
lemma share_of_estimate [Nonempty J] {l l' : J → ℝ≥0∞} {b : ℝ≥0∞} (hl : ∀ j, l' j ≠ ∞) (h1 : ∀ j, l j ≤ l' j) (h2 : ∀ j, l' j ≤ b * l j) :
    ∃ p : J → ℝ≥0∞, ∑ i, p i = 1 ∧ (∀ j, ∑ i, p i * l' i ≤ Fintype.card J * (p j * l' j)) ∧ ∀ j, ∑ i, p i * l i ≤ b * Fintype.card J * (p j * l j) := by
  obtain ⟨p, hp, h⟩ := exists_chances l' hl
  refine ⟨p, hp, h, fun j => ?_⟩
  calc _ ≤ ∑ i, p i * l' i := Finset.sum_le_sum fun i _ => mul_le_mul_right (h1 i) _
    _ ≤ Fintype.card J * (p j * (b * l j)) := (h j).trans (mul_le_mul_right (mul_le_mul_right (h2 j) _) _)
    _ = _ := by ring

/-! ### Additive errors -/

/-- The same world with `e` added to the loss of every episode. -/
noncomputable def taxed (G : World Θ J Y Pl) (e : ℝ≥0∞) : World Θ J Y Pl := { G with cost := fun σ θ => G.cost σ θ + e, cost_meas := fun σ => (G.cost_meas σ).add_const e }

lemma taxed_loss (e : ℝ≥0∞) {w : Hist J Y → I → ℝ≥0∞} {t : Hist J Y → I → Pl} (hw : ∀ H, ∑ i, w H i = 1) (θ : Θ) :
    ∀ n H, (taxed G e).loss w t n H θ = G.loss w t n H θ + n * e
  | 0, _ => by simp [World.loss, World.total]
  | n + 1, H => by
    have ih := taxed_loss e hw θ n (t := t)
    simp only [World.loss, World.total] at ih ⊢
    have h1 : ∀ i, ∫⁻ u, ((taxed G e).cost (t H i) θ + (taxed G e).total (fun σ θ _ => (taxed G e).cost σ θ) w t n (H ++ [((taxed G e).tree (t H i)).seen u]) θ) ∂(taxed G e).draw θ =
        ∫⁻ u, (G.cost (t H i) θ + G.total (fun σ θ _ => G.cost σ θ) w t n (H ++ [(G.tree (t H i)).seen u]) θ) ∂G.draw θ + (n + 1 : ℕ) * e := fun i => by
      have h2 : ∀ u, (taxed G e).cost (t H i) θ + (taxed G e).total (fun σ θ _ => (taxed G e).cost σ θ) w t n (H ++ [((taxed G e).tree (t H i)).seen u]) θ =
          (G.cost (t H i) θ + G.total (fun σ θ _ => G.cost σ θ) w t n (H ++ [(G.tree (t H i)).seen u]) θ) + (n + 1 : ℕ) * e := fun u => by
        rw [ih]; change G.cost (t H i) θ + e + (G.total (fun σ θ _ => G.cost σ θ) w t n (H ++ [(G.tree (t H i)).seen u]) θ + n * e) = _
        push_cast; ring
      rw [lintegral_congr h2]
      change ∫⁻ u, _ ∂G.draw θ = _
      rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]
    simp only [h1, mul_add, Finset.sum_add_distrib]
    rw [← Finset.sum_mul, hw, one_mul]

/-- A bound with factor `F` in the taxed world costs `F N e` more in the true one. -/
lemma untax {F e : ℝ≥0∞} {p : Hist J Y → J → ℝ≥0∞} {s : Hist J Y → J → Pl} {N : ℕ} (hw : ∀ H, ∑ i, w H i = 1)
    (h : ∫⁻ θ, (taxed G e).loss p s N [] θ ∂μ ≤ F * ∫⁻ θ, (taxed G e).loss w t N [] θ ∂μ) (hp : ∀ H, ∑ i, p H i = 1) :
    ∫⁻ θ, G.loss p s N [] θ ∂μ ≤ F * (∫⁻ θ, G.loss w t N [] θ ∂μ + N * e) := by
  simp only [taxed_loss e hw, taxed_loss e hp] at h
  rw [lintegral_add_right _ measurable_const, lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one] at h
  exact le_self_add.trans h

lemma expect_taxed {e : ℝ≥0∞} {H : Hist J Y} (hP : IsProbabilityMeasure (G.belief μ H)) (σ : Pl) : expect G μ H ((taxed G e).cost σ) = expect G μ H (G.cost σ) + e := by
  change ∫⁻ θ, (G.cost σ θ + e) ∂G.belief μ H = _
  rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]; rfl

/-- A prediction `l` within `e` of the loss, raised by `2 e`, is between the loss + `e` and the loss + `3 e`. -/
lemma padded {x l e : ℝ≥0∞} (h1 : x ≤ l + e) (h2 : l ≤ x + e) : x + e ≤ l + 2 * e ∧ l + 2 * e ≤ x + 3 * e :=
  ⟨by calc _ ≤ l + e + e := add_le_add h1 le_rfl
        _ = _ := by ring, by
      calc _ ≤ x + e + 2 * e := add_le_add h2 le_rfl
        _ = _ := by ring⟩

lemma pad_le {x m e : ℝ≥0∞} (h : m ≤ x + 3 * e) : m ≤ 3 * (x + e) :=
  h.trans (by rw [mul_add]; exact add_le_add (le_mul_of_one_le_left zero_le (by norm_num)) le_rfl)

/-- A draw that shares raised predictions `m` evenly shares loss + `e` up to a factor 3. -/
lemma padded_share {e : ℝ≥0∞} {H : Hist J Y} {s : J → Pl} {m p : J → ℝ≥0∞} (h1 : ∀ j, IsProbabilityMeasure (G.belief μ H) → expect G μ H (G.cost (s j)) + e ≤ m j)
    (h2 : ∀ j, IsProbabilityMeasure (G.belief μ H) → m j ≤ expect G μ H (G.cost (s j)) + 3 * e) {j : J}
    (h : IsProbabilityMeasure (G.belief μ H) → ∑ i, p i * m i ≤ Fintype.card J * (p j * m j)) :
    ∑ i, p i * expect (taxed G e) μ H ((taxed G e).cost (s i)) ≤ 3 * Fintype.card J * (p j * expect (taxed G e) μ H ((taxed G e).cost (s j))) := by
  rcases belief_or (G := G) (μ := μ) H with hP | h0
  · change ∑ i, p i * expect G μ H ((taxed G e).cost (s i)) ≤ 3 * Fintype.card J * (p j * expect G μ H ((taxed G e).cost (s j)))
    simp only [expect_taxed hP]
    calc _ ≤ ∑ i, p i * m i := Finset.sum_le_sum fun i _ => mul_le_mul_right (h1 _ hP) _
      _ ≤ Fintype.card J * (p j * m j) := h hP
      _ ≤ Fintype.card J * (p j * (3 * (expect G μ H (G.cost (s j)) + e))) := mul_le_mul_right (mul_le_mul_right (pad_le (h2 _ hP)) _) _
      _ = _ := by ring
  · have h4 : ∀ f, expect (taxed G e) μ H f = 0 := fun f => by change ∫⁻ θ, f θ ∂G.belief μ H = 0; rw [h0, lintegral_zero_measure]
    simp [h4]

/-- **Predicted losses off by `e` per episode.** `m H j`: a raised prediction for the plan for `j`, between its loss + `e` and its loss + `3 e` by the belief. A prediction within `e` of the loss, plus `2 e`, is one
(`padded`). Judge plans by (loss + `e`) per chance of a visit, to a factor `c`, with the old plan kept unless the new one is no worse. For every draw that gives the targets with a finite price at least
their share of `m`, as chances proportional to `1 / m` do (`exists_chances_on`), the loss is at most `3 c |J| r` times (loss of any other agent + `N e`). -/
theorem learned_ratio {e : ℝ≥0∞} {s : Hist J Y → J → Pl} {m : Hist J Y → J → ℝ≥0∞}
    (h1 : ∀ H j, IsProbabilityMeasure (G.belief μ H) → expect G μ H (G.cost (s H j)) + e ≤ m H j)
    (h2 : ∀ H j, IsProbabilityMeasure (G.belief μ H) → m H j ≤ expect G μ H (G.cost (s H j)) + 3 * e)
    (near : ∀ H σ j, expect G μ H (price (taxed G e) (s H j) j) ≤ c * expect G μ H (price (taxed G e) σ j))
    (keep : ∀ H o j, expect G μ (H ++ [o]) (price (taxed G e) (s (H ++ [o]) j) j) ≤ expect G μ (H ++ [o]) (price (taxed G e) (s H j) j))
    (hk : Clock G clock) (hr : ∀ σ, (span G σ).card ≤ r) {p : Hist J Y → J → ℝ≥0∞} (hp : ∀ H, ∑ i, p H i = 1)
    (hsh : ∀ H j, IsProbabilityMeasure (G.belief μ H) → expect G μ H (price (taxed G e) (s H j) j) ≠ ∞ → ∑ i, p H i * m H i ≤ Fintype.card J * (p H j * m H j))
    {w : Hist J Y → I → ℝ≥0∞} {t : Hist J Y → I → Pl} (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) :
    ∫⁻ θ, G.loss p s N [] θ ∂μ ≤ c * (3 * Fintype.card J) * r * (∫⁻ θ, G.loss w t N [] θ ∂μ + N * e) := by
  obtain ⟨j0⟩ : Nonempty J := by
    by_contra hJ; rw [not_nonempty_iff] at hJ; simpa using hp []
  have : Nonempty J := ⟨j0⟩
  let D : Sharer (taxed G e) μ (3 * Fintype.card J) := ⟨p, s, by simp, hp, fun H j hj => padded_share (h1 H) (h2 H) fun hP => hsh H j hP hj⟩
  exact untax hw (near_ratio D near keep hk hr hw N) hp

/-- **The same from predictions alone, when the chance of a visit does not depend on the world.** `m H σ`: a raised prediction for every plan, as above. For `j` take a plan whose
`m` / (chance of a visit to `j`) is within a factor `c` of the least. For every draw that gives each target some plan reaches at least its share of `m`, as chances proportional to `1 / m` do, the loss
is at most `9 c |J| r` times (loss of any other agent + `N e`). Nothing has to be kept, and nothing is asked after impossible histories. -/
theorem predicted_ratio [Finite Pl] [Nonempty Pl] {e : ℝ≥0∞} {R : Pl → J → ℝ≥0∞} (hR : ∀ σ j θ, G.reach σ j θ = R σ j)
    {m : Hist J Y → Pl → ℝ≥0∞} (h1 : ∀ H σ, IsProbabilityMeasure (G.belief μ H) → expect G μ H (G.cost σ) + e ≤ m H σ)
    (h2 : ∀ H σ, IsProbabilityMeasure (G.belief μ H) → m H σ ≤ expect G μ H (G.cost σ) + 3 * e) {s : Hist J Y → J → Pl}
    (hs : ∀ H σ j, IsProbabilityMeasure (G.belief μ H) → m H (s H j) / R (s H j) j ≤ c * (m H σ / R σ j)) (hk : Clock G clock) (hr : ∀ σ, (span G σ).card ≤ r)
    {p : Hist J Y → J → ℝ≥0∞} (hp : ∀ H, ∑ i, p H i = 1)
    (hsh : ∀ H j, IsProbabilityMeasure (G.belief μ H) → (∃ σ, R σ j ≠ 0) → ∑ i, p H i * m H (s H i) ≤ Fintype.card J * (p H j * m H (s H j)))
    {w : Hist J Y → I → ℝ≥0∞} {t : Hist J Y → I → Pl} (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) :
    ∫⁻ θ, G.loss p s N [] θ ∂μ ≤ 9 * c * Fintype.card J * r * (∫⁻ θ, G.loss w t N [] θ ∂μ + N * e) := by
  obtain ⟨θ₀⟩ : Nonempty Θ := by
    by_contra hne; rw [not_nonempty_iff] at hne; exact IsProbabilityMeasure.ne_zero μ (Measure.eq_zero_of_isEmpty μ)
  have hRt : ∀ σ j, R σ j ≠ ∞ := fun σ j => by rw [← hR σ j θ₀]; exact (prob_le_one.trans_lt ENNReal.one_lt_top).ne
  have : Nonempty J := by
    by_contra hJ; rw [not_nonempty_iff] at hJ; simpa using hp []
  have e1 : ∀ H, IsProbabilityMeasure (G.belief μ H) → ∀ σ j, expect G μ H (price (taxed G e) σ j) = (expect G μ H (G.cost σ) + e) / R σ j := fun H hP σ j => by
    rw [← expect_taxed hP]
    have : ∀ θ, price (taxed G e) σ j θ = (taxed G e).cost σ θ * (R σ j)⁻¹ := fun θ => by
      rw [← hR σ j θ, ← div_eq_mul_inv]; rfl
    simp only [expect, this, div_eq_mul_inv]
    exact lintegral_mul_const _ ((taxed G e).cost_meas σ)
  let D : Sharer (taxed G e) μ (3 * Fintype.card J) := ⟨p, s, by simp, hp, fun H j hj => padded_share (fun _ => h1 H _) (fun _ => h2 H _) fun hP => by
    by_cases h : ∃ σ, R σ j ≠ 0
    · exact hsh H j hP h
    · -- no plan reaches `j`, so a finite price means `m = 0` for its plan, and then for all plans chosen
      push Not at h
      change expect G μ H (price (taxed G e) (s H j) j) ≠ ∞ at hj
      rw [e1 H hP, h] at hj
      have h0 : expect G μ H (G.cost (s H j)) + e = 0 := by
        by_contra h0; exact hj (ENNReal.div_zero h0)
      have h3 : m H (s H j) = 0 := by simpa [h0] using pad_le (h2 H (s H j) hP)
      have h5 : ∀ i, m H (s H i) = 0 := fun i => by
        have := hs H (s H j) i hP
        rw [h3, ENNReal.zero_div, mul_zero, nonpos_iff_eq_zero, ENNReal.div_eq_zero_iff] at this
        exact this.resolve_right (hRt _ _)
      simp [h5]⟩
  have near : ∀ H σ j, expect G μ H (price (taxed G e) (D.s H j) j) ≤ 3 * c * expect G μ H (price (taxed G e) σ j) := fun H σ j => by
    rcases belief_or (G := G) (μ := μ) H with hP | h0
    · rw [e1 H hP, e1 H hP]
      calc _ ≤ m H (s H j) / R (s H j) j := ENNReal.div_le_div_right (h1 _ _ hP) _
        _ ≤ c * (m H σ / R σ j) := hs H σ j hP
        _ ≤ c * ((3 * (expect G μ H (G.cost σ) + e)) / R σ j) := mul_le_mul_right (ENNReal.div_le_div_right (pad_le (h2 _ _ hP)) _) _
        _ = _ := by simp only [div_eq_mul_inv]; ring
    · have h4 : ∀ f, expect G μ H f = 0 := fun f => by rw [expect, h0, lintegral_zero_measure]
      simp [h4]
  have h := untax (t := t) hw (known_ratio (G := taxed G e) (t := t) D near hR hk hr hw N) hp
  calc _ ≤ _ := h
    _ = _ := by ring

/-- Two worlds, two behaviours, a target for each, nothing to see there. In world `g` behaviour `g` loses 0 and the other one `2 e`. -/
noncomputable def twins (e : ℝ≥0∞) : World Bool Bool Unit Bool := ⟨fun _ => Kernel.const _ (Measure.dirac ()), fun _ => inferInstance, fun a => .ask a fun _ => .stop,
  fun a g => if a = g then 0 else 2 * e, fun _ => measurable_of_countable _⟩

lemma twins_visit (e) (a j : Bool) (u) : j ∈ ((twins e).tree a).visit u ↔ j = a := by simp [twins, Tree.visit]

/-- Taking behaviour `j` for target `j` is best for each belief, as `learned_ratio` asks with `c = 1`. -/
lemma twins_near {e : ℝ≥0∞} (h0 : e ≠ 0) (μ : Measure Bool) [IsProbabilityMeasure μ] (H σ j) :
    expect (twins e) μ H (price (taxed (twins e) e) j j) ≤ expect (twins e) μ H (price (taxed (twins e) e) σ j) := by
  refine lintegral_mono fun θ => ?_
  by_cases h : j = σ
  · rw [h]
  · have hr : (twins e).reach σ j θ = 0 := by simp [World.reach, twins_visit, h]
    have : price (taxed (twins e) e) σ j θ = ∞ := by
      change ((twins e).cost σ θ + e) / (twins e).reach σ j θ = ∞
      rw [hr, ENNReal.div_zero]; simp [h0]
    rw [this]; exact le_top

/-- **An error of `e` per episode costs `N e`.** In `twins` the prediction `e` for both behaviours is within `e` of the truth in both worlds. An agent that sees nothing else acts the same in both,
and loses at least `N e` in one of them. There some agent loses 0. -/
theorem error_costs (e : ℝ≥0∞) {w : Hist Bool Unit → I → ℝ≥0∞} {t : Hist Bool Unit → I → Bool} (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) :
    ∃ g : Bool, N * e ≤ (twins e).loss w t N [] g ∧ plain (twins e) (fun _ => g) N [] g = 0 := by
  set G := twins e with hG
  have h1 : ∀ n H, G.loss w t n H false + G.loss w t n H true = 2 * (n * e) := by
    intro n
    induction n with
    | zero => intro H; simp [World.loss, World.total]
    | succ n ih =>
      intro H
      have hu : ∀ g i, ∫⁻ u, (G.cost (t H i) g + G.loss w t n (H ++ [(G.tree (t H i)).seen u]) g) ∂G.draw g =
          G.cost (t H i) g + G.loss w t n (H ++ [(G.tree (t H i)).seen fun _ => ()]) g := fun g i => by
        have h0 : ∀ u : Bool → Unit, G.cost (t H i) g + G.loss w t n (H ++ [(G.tree (t H i)).seen u]) g =
            G.cost (t H i) g + G.loss w t n (H ++ [(G.tree (t H i)).seen fun _ => ()]) g := fun u => by rw [Subsingleton.elim u fun _ => ()]
        rw [lintegral_congr h0, lintegral_const, measure_univ, mul_one]
      have e1 : ∀ g, G.loss w t (n + 1) H g = ∑ i, w H i * (G.cost (t H i) g + G.loss w t n (H ++ [(G.tree (t H i)).seen fun _ => ()]) g) := fun g => by
        rw [Finset.sum_congr rfl fun i _ => congrArg (w H i * ·) (hu g i).symm]; rfl
      rw [e1, e1, ← Finset.sum_add_distrib]
      have e2 : ∀ i, G.cost (t H i) false + G.cost (t H i) true = 2 * e := fun i => by
        change (if t H i = false then 0 else 2 * e) + (if t H i = true then 0 else 2 * e) = _
        cases t H i <;> simp
      calc _ = ∑ i, w H i * (2 * e + 2 * (n * e)) := Finset.sum_congr rfl fun i _ => by rw [← mul_add, add_add_add_comm, e2, ih]
        _ = _ := by rw [← Finset.sum_mul, hw, one_mul]; push_cast; ring
  have h2 : ∀ g n H, plain G (fun _ => g) n H g = 0 := by
    intro g n
    induction n with
    | zero => intro H; rfl
    | succ n ih =>
      intro H
      have hc : G.cost g g = 0 := if_pos rfl
      simp only [plain, World.loss] at ih ⊢
      simp [World.total, ih, hc]
  by_cases h3 : N * e ≤ G.loss w t N [] false
  · exact ⟨false, h3, h2 _ _ _⟩
  · refine ⟨true, ?_, h2 _ _ _⟩
    by_contra h4
    have := ENNReal.add_lt_add (not_le.1 h3) (not_le.1 h4)
    rw [h1, two_mul] at this
    exact lt_irrefl _ this

end Rules

end Target
end Bamdp

#print axioms Bamdp.Target.near_ratio
#print axioms Bamdp.Target.known_ratio
#print axioms Bamdp.Target.keepRule_ok
#print axioms Bamdp.Target.learned_ratio
#print axioms Bamdp.Target.predicted_ratio
#print axioms Bamdp.Target.error_costs
