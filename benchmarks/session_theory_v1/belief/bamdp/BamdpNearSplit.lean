import BamdpPlan
import BamdpBeliefOnlyRate

/-!
# Prediction errors paid once

If some prediction is at most `3 e`, play that plan. Else draw as before, by the raw predictions.
`split_learned`: loss at most `2 c |J| r L + 4 N e`, moves may be unknown. `split_known`: `4 c |J| r L + 4 N e` with known moves. `L` is the loss of any other agent. In `learned_ratio` and `rough_ratio` the factor also multiplies
`N e`, and for that rule it has to (`tax_needed` in `BamdpPlanSearch`). `error_costs` has `N e` from below, so the error term is settled up to 4 and a multiple of `L`.
`greedy_near`: a plan within `δ` of the least expected loss gives `N L + N δ`. For `N ≤ 9 c |J| r` no bound of this kind here is better.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Target
variable {Θ J Y Pl I : Type*} [MeasurableSpace Θ] [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] [Fintype J] [DecidableEq J] [Fintype I]
  {G : World Θ J Y Pl} {μ : Measure Θ} [IsProbabilityMeasure μ]
section Main
variable {N : ℕ} {h : Hist J Y → Pl} {c : J → ℕ} {b : J} {p : Hist J Y → J → ℝ≥0∞} {s : Hist J Y → J → Pl} {ρ κ δ : ℝ≥0∞} {K : Hist J Y → J → Θ → ℝ≥0∞}
  {clock : Finset J} {z : Tape J Y N} {H : Hist J Y} {F : Hist J Y → Prop}
variable (hKm : ∀ H j, Measurable (K H j))
  (hcov : ∀ H, ¬ F H → ∀ j, ∫⁻ θ, G.like H θ * (G.cost (s H j) θ + (1 - G.reach (s H j) j θ) * K H j θ) ∂μ ≤ ∫⁻ θ, G.like H θ * K H j θ ∂μ)
  (hflag : ∀ H, F H → ∀ i, ∫⁻ θ, G.like H θ * G.cost (s H i) θ ∂μ ≤ ∫⁻ θ, G.like H θ * δ ∂μ)
  (hkeep : ∀ H i u j, j ∉ (G.tree (s H i)).visit u → ∫⁻ θ, G.like (H ++ [(G.tree (s H i)).seen u]) θ * K (H ++ [(G.tree (s H i)).seen u]) j θ ∂μ ≤
    ∫⁻ θ, G.like (H ++ [(G.tree (s H i)).seen u]) θ * K H j θ ∂μ)
  (hopen : ∀ H σ j, ∫⁻ θ, G.like H θ * K H j θ ∂μ ≤ ∫⁻ θ, G.like H θ * (κ * price G σ j θ) ∂μ)
  (hρ : ρ ≠ 0) (hshare : ∀ H, ¬ F H → ∀ j, ∫⁻ θ, G.like H θ * K H j θ ∂μ ≠ ∞ →
    ∑ i, p H i * ∫⁻ θ, G.like H θ * G.cost (s H i) θ ∂μ ≤ ρ * (p H j * ∫⁻ θ, G.like H θ * G.cost (s H j) θ ∂μ))
  (hp : ∀ H, ∑ i, p H i = 1) (hk : Clock G clock)

include hKm hcov hflag hkeep hopen hρ hshare hp hk in
/-- The rule's loss from the counts `c` on, against what it owes there. -/
lemma split_owed : ∀ n (c : J → ℕ) (z : Tape J Y N) (H : Hist J Y) (σ₀ : Pl) (b : J), (∀ j, c j + n ≤ N) → ∑ j ∈ clock, c j + n ≤ N →
    ahead G h N 0 [] z c = some (σ₀, b) →
    ∫⁻ θ, G.like H θ * G.loss p s n H θ ∂μ ≤ ρ * ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ + ∫⁻ θ, G.like H θ * (n * δ) ∂μ := by
  intro n
  induction n with
  | zero => intro c z H σ₀ b _ _ _; simp [World.loss, World.total]
  | succ n ih =>
    intro c z H σ₀ b hc hC hb
    by_cases ht : ∫⁻ θ, G.like H θ * K H b θ ∂μ = ∞
    · have h0 : ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ = ∞ :=
        top_unique (ht.symm.le.trans (lintegral_mono fun θ => mul_le_mul_right (le_add_of_nonneg_right zero_le) _))
      rw [h0, ENNReal.mul_top hρ, top_add]; exact le_top
    set D : J → (J → Y) → Θ → ℝ≥0∞ := fun i u θ => (if b ∈ (G.tree (s H i)).visit u then 0 else K H b θ) +
      κ * ∫⁻ y, rest G h N 0 [] (splice (adv (G.tree (s H i)) c u) (put c z u) y) c θ ∂law G N θ with hD
    have mD : ∀ i u, Measurable (D i u) := fun i u => Measurable.add (by split_ifs; exacts [measurable_const, hKm _ _]) ((meas_law fun y => meas_rest N 0 []).const_mul _)
    have hcN : ∀ j, c j < N := fun j => by have := hc j; omega
    have h1 : ∀ i, ∫⁻ θ, G.like H θ * ∫⁻ u, G.loss p s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ ∂μ ≤
        ρ * ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ + ∫⁻ θ, G.like H θ * (n * δ) ∂μ := fun i => by
      have e : ρ * ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ + ∫⁻ θ, G.like H θ * (n * δ) ∂μ = ∫⁻ θ, G.like H θ * ∫⁻ u, (ρ * D i u θ + n * δ) ∂G.draw θ ∂μ := by
        rw [← lintegral_const_mul _ (like_mul H (meas_draw (mD i))), ← lintegral_add_left ((like_mul H (meas_draw (mD i))).const_mul _)]
        refine lintegral_congr fun θ => ?_
        rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one, lintegral_const_mul _ Measurable.of_discrete, mul_add, mul_left_comm]
      rw [e]
      refine split_le H _ (fun u u' hu => by rw [hu]) (fun u u' hu => ?_) (fun u => meas_loss n _) (fun u => ((mD i u).const_mul ρ).add_const _) fun u => ?_
      · funext θ; simp only [hD, splice_put hu, (visit_of_seen hu).1]
      · have e2 : ∫⁻ θ, G.like (H ++ [(G.tree (s H i)).seen u]) θ * (ρ * D i u θ + n * δ) ∂μ = ρ * ∫⁻ θ, G.like (H ++ [(G.tree (s H i)).seen u]) θ * D i u θ ∂μ +
            ∫⁻ θ, G.like (H ++ [(G.tree (s H i)).seen u]) θ * (n * δ) ∂μ := by
          rw [← lintegral_const_mul _ (like_mul _ (mD i u)), ← lintegral_add_left ((like_mul _ (mD i u)).const_mul _)]; exact lintegral_congr fun θ => by rw [mul_add, mul_left_comm]
        rw [e2]
        have h2 : ∑ j ∈ clock, adv (G.tree (s H i)) c u j + n ≤ N := by rw [clock_adv hk]; omega
        have h3 : ∀ j, adv (G.tree (s H i)) c u j + n ≤ N := fun j => by have := hc j; unfold adv; split_ifs <;> omega
        rcases Nat.eq_zero_or_pos n with rfl | hn
        · simp [World.loss, World.total]
        · obtain ⟨⟨σ', b'⟩, hb'⟩ := exists_ahead (G := G) (h := h) (y := put c z u) (c := adv (G.tree (s H i)) c u) hk N 0 [] (fun _ => Nat.zero_le _) (by simp; omega)
          exact (ih _ _ _ σ' b' h3 h2 hb').trans (add_le_add (mul_le_mul_right (owed_le' hKm hkeep hopen hb H i u _ rfl _ rfl hb') _) le_rfl)
    have h4 : ∀ i, ∀ g : Prop, (g → ¬ F H) → (if g ∧ i = b then ∫⁻ θ, G.like H θ * G.cost (s H b) θ ∂μ else 0) + ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ ≤
        ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ := fun i g hg => by
      have e : ∀ θ, ∫⁻ u, D i u θ ∂G.draw θ = (1 - G.reach (s H i) b θ) * K H b θ + κ * ∫⁻ y, rest G h N 0 [] (splice c z y) c θ ∂law G N θ := fun θ => by
        rw [hD, lintegral_add_left Measurable.of_discrete, skip, lintegral_const_mul _ Measurable.of_discrete, resample G θ hcN (G.tree (s H i)) z fun y => rest G h N 0 [] y c θ]
      have m0 : Measurable fun θ => G.like H θ * ((1 - G.reach (s H i) b θ) * K H b θ) := like_mul H ((measurable_const.sub (meas_reach _ _)).mul (hKm _ _))
      simp only [e, owed', mul_add]
      rw [lintegral_add_left m0, lintegral_add_left (like_mul H (hKm _ _)), ← add_assoc]
      refine add_le_add ?_ le_rfl
      split_ifs with hi
      · obtain ⟨hgg, hi⟩ := hi
        subst hi
        rw [← lintegral_add_left (like_mul H (G.cost_meas _))]
        simp only [← mul_add]
        exact hcov H (hg hgg) i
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
    have hd : ∫⁻ θ, G.like H θ * ((n + 1 : ℕ) * δ) ∂μ = ∫⁻ θ, G.like H θ * δ ∂μ + ∫⁻ θ, G.like H θ * (n * δ) ∂μ := by
      rw [← lintegral_add_left ((meas_like H).mul_const _)]; exact lintegral_congr fun θ => by push_cast; ring
    have h5 : ∑ i, p H i * ∫⁻ θ, G.like H θ * ∫⁻ u, G.loss p s n (H ++ [(G.tree (s H i)).seen u]) θ ∂G.draw θ ∂μ ≤
        ρ * ∑ i, p H i * ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ + ∫⁻ θ, G.like H θ * (n * δ) ∂μ := by
      calc _ ≤ ∑ i, p H i * (ρ * ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ + ∫⁻ θ, G.like H θ * (n * δ) ∂μ) := Finset.sum_le_sum fun i _ => mul_le_mul_right (h1 i) _
        _ = _ := by
          simp only [mul_add, Finset.sum_add_distrib]
          rw [← Finset.sum_mul, hp, one_mul, Finset.mul_sum]
          congr 1; exact Finset.sum_congr rfl fun i _ => mul_left_comm _ _ _
    rw [hd]
    simp only [mul_add, Finset.sum_add_distrib]
    by_cases hF : F H
    · have h6 : ∑ i, p H i * ∫⁻ θ, G.like H θ * G.cost (s H i) θ ∂μ ≤ ∫⁻ θ, G.like H θ * δ ∂μ := by
        calc _ ≤ ∑ i, p H i * ∫⁻ θ, G.like H θ * δ ∂μ := Finset.sum_le_sum fun i _ => mul_le_mul_right (hflag H hF i) _
          _ = _ := by rw [← Finset.sum_mul, hp, one_mul]
      have h7 : ∑ i, p H i * ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ ≤ ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ := by
        calc _ ≤ ∑ i, p H i * ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ := Finset.sum_le_sum fun i _ => mul_le_mul_right (by simpa using h4 i False (fun h => h.elim)) _
          _ = _ := by rw [← Finset.sum_mul, hp, one_mul]
      calc _ ≤ ∫⁻ θ, G.like H θ * δ ∂μ + (ρ * ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ + ∫⁻ θ, G.like H θ * (n * δ) ∂μ) := add_le_add h6 (h5.trans (add_le_add (mul_le_mul_right h7 _) le_rfl))
        _ = _ := by ring
    · have h7 : (∑ i, p H i * ((if i = b then ∫⁻ θ, G.like H θ * G.cost (s H b) θ ∂μ else 0) + ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ)) ≤
          ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ := by
        calc _ ≤ ∑ i, p H i * ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ := Finset.sum_le_sum fun i _ => mul_le_mul_right (by simpa using h4 i True (fun _ => hF)) _
          _ = _ := by rw [← Finset.sum_mul, hp, one_mul]
      calc _ ≤ ρ * (p H b * ∫⁻ θ, G.like H θ * G.cost (s H b) θ ∂μ) + (ρ * ∑ i, p H i * ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ + ∫⁻ θ, G.like H θ * (n * δ) ∂μ) :=
            add_le_add (hshare H hF b ht) h5
        _ = ρ * (∑ i, p H i * ((if i = b then ∫⁻ θ, G.like H θ * G.cost (s H b) θ ∂μ else 0) + ∫⁻ θ, G.like H θ * ∫⁻ u, D i u θ ∂G.draw θ ∂μ)) + ∫⁻ θ, G.like H θ * (n * δ) ∂μ := by
            simp only [mul_add, Finset.sum_add_distrib, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true]; ring
        _ ≤ ρ * ∫⁻ θ, G.like H θ * owed' G h K κ H b c z θ ∂μ + ∫⁻ θ, G.like H θ * (n * δ) ∂μ := add_le_add (mul_le_mul_right h7 _) le_rfl
        _ ≤ _ := add_le_add le_rfl le_add_self

include hKm hcov hflag hkeep hopen hρ hshare hp hk in
/-- Against a competitor that draws no lots. -/
theorem split_plain {r : ℕ} (hr : ∀ σ, (span G σ).card ≤ r) (n : ℕ) :
    ∫⁻ θ, G.loss p s n [] θ ∂μ ≤ κ * ρ * r * ∫⁻ θ, G.loss (fun _ (_ : Unit) => 1) (fun H _ => h H) n [] θ ∂μ + n * δ := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [World.loss, World.total]
  let z : Tape J Y n := fun _ => default
  have hl : ∀ θ, G.like [] θ = 1 := fun θ => rfl
  obtain ⟨⟨σ₀, b⟩, hb⟩ := exists_ahead (G := G) (h := h) (y := z) (c := 0) hk n 0 [] (fun _ => le_rfl) (by simpa using hn)
  have h1 := split_owed (N := n) hKm hcov hflag hkeep hopen hρ hshare hp hk n 0 z [] σ₀ b (by simp) (by simp) hb
  simp only [hl, one_mul, lintegral_const, measure_univ, mul_one] at h1
  refine h1.trans (add_le_add ?_ le_rfl)
  rw [mul_assoc, mul_comm κ, mul_assoc]
  refine mul_le_mul_right ?_ _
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

section Use
variable {clock : Finset J} {r : ℕ} {c e : ℝ≥0∞} {w : Hist J Y → I → ℝ≥0∞} {t : Hist J Y → I → Pl}

/-- Where no prediction is below `3 e`, predictions within `e` are right to a factor. -/
lemma far {x l e : ℝ≥0∞} (h1 : l ≤ x + e) (h2 : x ≤ l + e) (h : 3 * e < x) : l ≤ 4 / 3 * x ∧ x ≤ 3 / 2 * l := by
  have he : e ≠ ∞ := by rintro rfl; simp at h
  have h3 : 2 * e ≤ l := by
    have : 2 * e + e ≤ l + e := by calc _ = 3 * e := by ring
      _ ≤ _ := h.le.trans h2
    exact (ENNReal.add_le_add_iff_right he).1 this
  constructor
  · refine (ENNReal.mul_le_mul_iff_right (a := 3) (by norm_num) (by norm_num)).1 ?_
    calc 3 * l ≤ 3 * x + 3 * e := (mul_le_mul_right h1 3).trans (le_of_eq (by ring))
      _ ≤ 3 * x + x := add_le_add le_rfl h.le
      _ = (3 * (4 / 3)) * x := by rw [ENNReal.mul_div_cancel (by norm_num) (by norm_num)]; ring
      _ = _ := by ring
  · refine (ENNReal.mul_le_mul_iff_right (a := 2) (by norm_num) (by norm_num)).1 ?_
    calc 2 * x ≤ 2 * l + 2 * e := (mul_le_mul_right h2 2).trans (le_of_eq (by ring))
      _ ≤ 2 * l + l := add_le_add le_rfl h3
      _ = (2 * (3 / 2)) * l := by rw [ENNReal.mul_div_cancel (by norm_num) (by norm_num)]; ring
      _ = _ := by ring

lemma two : (4 / 3 : ℝ≥0∞) * (3 / 2) = 2 := by
  rw [show (4 : ℝ≥0∞) = 2 * 2 by norm_num, mul_div_assoc, mul_assoc, ENNReal.div_mul_div_cancel (by norm_num) (by norm_num), ENNReal.mul_div_cancel (by norm_num) (by norm_num)]

lemma share_far {x l p : J → ℝ≥0∞} (h : ∀ i, l i ≤ 4 / 3 * x i ∧ x i ≤ 3 / 2 * l i) {j : J} (hs : ∑ i, p i * x i ≤ Fintype.card J * (p j * x j)) :
    ∑ i, p i * l i ≤ 2 * Fintype.card J * (p j * l j) := by
  calc _ ≤ ∑ i, p i * (4 / 3 * x i) := Finset.sum_le_sum fun i _ => mul_le_mul_right (h i).1 _
    _ = 4 / 3 * ∑ i, p i * x i := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    _ ≤ 4 / 3 * (Fintype.card J * (p j * (3 / 2 * l j))) := mul_le_mul_right (hs.trans (mul_le_mul_right (mul_le_mul_right (h j).2 _) _)) _
    _ = (4 / 3 * (3 / 2)) * Fintype.card J * (p j * l j) := by ring
    _ = _ := by rw [two]

lemma share_like {H : Hist J Y} (h0 : mass G μ H ≠ 0) {ρ : ℝ≥0∞} {p : J → ℝ≥0∞} {s : J → Pl} {j : J}
    (h : ∑ i, p i * expect G μ H (G.cost (s i)) ≤ ρ * (p j * expect G μ H (G.cost (s j)))) :
    ∑ i, p i * ∫⁻ θ, G.like H θ * G.cost (s i) θ ∂μ ≤ ρ * (p j * ∫⁻ θ, G.like H θ * G.cost (s j) θ ∂μ) := by
  simp only [like_lintegral h0 (G.cost_meas _)]
  calc _ = mass G μ H * ∑ i, p i * expect G μ H (G.cost (s i)) := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by rw [expect]; ring
    _ ≤ mass G μ H * (ρ * (p j * expect G μ H (G.cost (s j)))) := mul_le_mul_right h _
    _ = _ := by rw [expect]; ring

lemma mass_ne {H : Hist J Y} (h : IsProbabilityMeasure (G.belief μ H)) : mass G μ H ≠ 0 := fun h0 => by
  have : G.belief μ H = 0 := by
    rw [World.belief, (withDensity_eq_zero_iff (meas_like H).aemeasurable).2 ((lintegral_eq_zero_iff (meas_like H)).1 h0), smul_zero]
  exact IsProbabilityMeasure.ne_zero _ this

/-- **Unknown moves, errors paid once.** `q H j`: the plan kept for `j`. `x H j`: its predicted loss, right to `e`. If some prediction is at most `3 e`, play such a plan. Else draw by the predictions, not raised.
The loss is at most `2 c |J| r` times that of any other agent, plus `4 N e`. -/
theorem split_learned {q s : Hist J Y → J → Pl} {x p : Hist J Y → J → ℝ≥0∞}
    (h1 : ∀ H j, IsProbabilityMeasure (G.belief μ H) → expect G μ H (G.cost (q H j)) ≤ x H j + e)
    (h2 : ∀ H j, IsProbabilityMeasure (G.belief μ H) → x H j ≤ expect G μ H (G.cost (q H j)) + e)
    (near : ∀ H σ j, expect G μ H (price G (q H j) j) ≤ c * expect G μ H (price G σ j))
    (keep : ∀ H o j, expect G μ (H ++ [o]) (price G (q (H ++ [o]) j) j) ≤ expect G μ (H ++ [o]) (price G (q H j) j))
    (low : ∀ H, (∃ j, x H j ≤ 3 * e) → ∀ i, ∃ j, s H i = q H j ∧ x H j ≤ 3 * e)
    (high : ∀ H, (¬ ∃ j, x H j ≤ 3 * e) → s H = q H ∧ ∀ j, expect G μ H (price G (q H j) j) ≠ ∞ → ∑ i, p H i * x H i ≤ Fintype.card J * (p H j * x H j))
    (hp : ∀ H, ∑ i, p H i = 1) (hk : Clock G clock) (hr : ∀ σ, (span G σ).card ≤ r) (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) :
    ∫⁻ θ, G.loss p s N [] θ ∂μ ≤ c * (2 * Fintype.card J) * r * ∫⁻ θ, G.loss w t N [] θ ∂μ + N * (4 * e) := by
  obtain ⟨j0⟩ : Nonempty J := by
    by_contra hJ; rw [not_nonempty_iff] at hJ; simpa using hp []
  have : Nonempty J := ⟨j0⟩
  obtain ⟨h, hh⟩ := exists_plain (G := G) (μ := μ) (s := t) hw N
  refine (split_plain (K := fun H j => price G (q H j) j) (h := h) (F := fun H => IsProbabilityMeasure (G.belief μ H) → ∃ j, x H j ≤ 3 * e) (κ := c) (ρ := 2 * Fintype.card J) (δ := 4 * e)
    (fun H j => meas_price G _ _) (fun H hF j => ?_) (fun H hF i => ?_) (fun H i u j _ => expect_like (meas_price G _ _) (meas_price G _ _) fun _ => keep H _ j) (fun H σ j => ?_) (by simp)
    (fun H hF j hj => ?_) hp hk hr N).trans (add_le_add (mul_le_mul_right hh _) le_rfl)
  · push Not at hF
    rw [(high H (by push Not; exact hF.2)).1]
    exact lintegral_mono fun θ => mul_le_mul_right (cover _ _ θ) _
  · refine expect_like (G.cost_meas _) measurable_const fun hP => ?_
    obtain ⟨j, hj, h3⟩ := low H (hF hP) i
    rw [hj, expect, expect, lintegral_const, measure_univ, mul_one]
    exact (h1 H j hP).trans ((add_le_add h3 le_rfl).trans (le_of_eq (by ring)))
  · refine expect_like (meas_price G _ _) ((meas_price G _ _).const_mul _) fun _ => (near H σ j).trans (le_of_eq ?_)
    exact (lintegral_const_mul _ (meas_price G _ _)).symm
  · push Not at hF
    obtain ⟨hP, h3⟩ := hF
    obtain ⟨e1, e2⟩ := high H (by push Not; exact h3)
    rw [e1]
    refine share_like (mass_ne hP) (share_far (x := x H) (fun i => far (h1 H i hP) (h2 H i hP) (h3 i)) (e2 j ?_))
    exact belief_ne_top hP (meas_price G _ _) hj

/-- **Known moves, errors paid once.** `x H σ`: predicted loss of every plan, right to `e`. If some prediction is at most `3 e`, play such a plan. Else the rule of `predicted_ratio`, with predictions that are not raised.
Factor `4 c |J| r` on the loss of the other agent, and `4 N e` more. -/
theorem split_known [Finite Pl] [Nonempty Pl] {R : Pl → J → ℝ≥0∞} (hR : ∀ σ j θ, G.reach σ j θ = R σ j) (hc0 : c ≠ 0) {s : Hist J Y → J → Pl} {x : Hist J Y → Pl → ℝ≥0∞} {p : Hist J Y → J → ℝ≥0∞}
    (h1 : ∀ H σ, IsProbabilityMeasure (G.belief μ H) → expect G μ H (G.cost σ) ≤ x H σ + e)
    (h2 : ∀ H σ, IsProbabilityMeasure (G.belief μ H) → x H σ ≤ expect G μ H (G.cost σ) + e)
    (low : ∀ H, (∃ σ, x H σ ≤ 3 * e) → ∀ i, x H (s H i) ≤ 3 * e)
    (high : ∀ H, (¬ ∃ σ, x H σ ≤ 3 * e) → (∀ σ j, x H (s H j) / R (s H j) j ≤ c * (x H σ / R σ j)) ∧
      ∀ j, (∃ σ, R σ j ≠ 0) → ∑ i, p H i * x H (s H i) ≤ Fintype.card J * (p H j * x H (s H j)))
    (hp : ∀ H, ∑ i, p H i = 1) (hk : Clock G clock) (hr : ∀ σ, (span G σ).card ≤ r) (hw : ∀ H, ∑ i, w H i = 1) (N : ℕ) :
    ∫⁻ θ, G.loss p s N [] θ ∂μ ≤ 4 * c * Fintype.card J * r * ∫⁻ θ, G.loss w t N [] θ ∂μ + N * (4 * e) := by
  obtain ⟨j0⟩ : Nonempty J := by
    by_contra hJ; rw [not_nonempty_iff] at hJ; simpa using hp []
  have : Nonempty J := ⟨j0⟩
  obtain ⟨θ₀⟩ : Nonempty Θ := by
    by_contra hne; rw [not_nonempty_iff] at hne; exact IsProbabilityMeasure.ne_zero μ (Measure.eq_zero_of_isEmpty μ)
  have hR1 : ∀ σ j, R σ j ≤ 1 := fun σ j => by rw [← hR σ j θ₀]; exact prob_le_one
  have hRt : ∀ σ j, R σ j ≠ ∞ := fun σ j => ((hR1 σ j).trans_lt ENNReal.one_lt_top).ne
  obtain ⟨h, hh⟩ := exists_plain (G := G) (μ := μ) (s := t) hw N
  choose b hb using fun (H : Hist J Y) (j : J) => Finite.exists_min fun σ : Pl => ∫⁻ θ, G.like H θ * price G σ j θ ∂μ
  have pr : ∀ H σ j, expect G μ H (price G σ j) = expect G μ H (G.cost σ) / R σ j := fun H σ j => by
    simp only [expect, price, hR, div_eq_mul_inv]; exact lintegral_mul_const _ (G.cost_meas σ)
  have lc : ∀ H σ j (a : ℝ≥0∞), ∫⁻ θ, G.like H θ * (a * price G σ j θ) ∂μ = a * ∫⁻ θ, G.like H θ * price G σ j θ ∂μ := fun H σ j a => by
    rw [← lintegral_const_mul _ (like_mul H (meas_price G _ _))]; exact lintegral_congr fun θ => mul_left_comm _ _ _
  have fin := split_plain (μ := μ) (p := p) (s := s) (K := fun H j θ => 2 * c * price G (b H j) j θ) (h := h) (F := fun H => IsProbabilityMeasure (G.belief μ H) → ∃ σ, x H σ ≤ 3 * e) (κ := 2 * c) (ρ := 2 * Fintype.card J) (δ := 4 * e)
    (fun H j => (meas_price G _ _).const_mul _) (fun H hF j => ?_) (fun H hF i => ?_) (fun H i u j _ => ?_) (fun H σ j => ?_) (by simp) (fun H hF j hj => ?_) hp hk hr N
  · refine fin.trans (add_le_add ((mul_le_mul_right hh _).trans (le_of_eq (by ring))) le_rfl)
  · push Not at hF
    obtain ⟨hP, h3⟩ := hF
    have h0 := mass_ne hP
    set l := fun σ => expect G μ H (G.cost σ)
    have hf : ∀ σ, l σ ≤ 4 / 3 * x H σ ∧ x H σ ≤ 3 / 2 * l σ := fun σ => far (h1 H σ hP) (h2 H σ hP) (h3 σ)
    have e1 : ∀ (σ : Pl) (a : ℝ≥0∞), ∫⁻ θ, G.like H θ * (a * price G σ j θ) ∂μ = mass G μ H * (a * (l σ / R σ j)) := fun σ a => by
      rw [lc, like_lintegral h0 (meas_price G _ _), ← pr, expect]; ring
    have e2 : ∫⁻ θ, G.like H θ * (G.cost (s H j) θ + (1 - G.reach (s H j) j θ) * (2 * c * price G (b H j) j θ)) ∂μ =
        mass G μ H * (l (s H j) + (1 - R (s H j) j) * (2 * c * (l (b H j) / R (b H j) j))) := by
      simp only [mul_add, hR, ← mul_assoc (1 - R (s H j) j)]
      rw [lintegral_add_left (like_mul H (G.cost_meas _)), e1, like_lintegral h0 (G.cost_meas _)]; rfl
    rw [e1, e2]
    refine mul_le_mul_right ?_ _
    set m := 2 * c * (l (b H j) / R (b H j) j)
    have hl0 : l (s H j) ≠ 0 := fun h => by
      have := (hf (s H j)).2; rw [h, mul_zero] at this
      exact absurd (h3 (s H j)) (not_lt.2 (this.trans zero_le))
    by_cases hm : m = ∞
    · rw [hm]; exact le_top
    have h5 : l (s H j) / R (s H j) j ≤ m := by
      calc _ ≤ 4 / 3 * x H (s H j) / R (s H j) j := ENNReal.div_le_div_right (hf _).1 _
        _ = 4 / 3 * (x H (s H j) / R (s H j) j) := mul_div_assoc _ _ _
        _ ≤ 4 / 3 * (c * (3 / 2 * l (b H j) / R (b H j) j)) := mul_le_mul_right (((high H (by push Not; exact h3)).1 (b H j) j).trans (mul_le_mul_right (ENNReal.div_le_div_right (hf _).2 _) _)) _
        _ = (4 / 3 * (3 / 2)) * c * (l (b H j) / R (b H j) j) := by rw [mul_div_assoc]; ring
        _ = m := by rw [two]
    have hRs : R (s H j) j ≠ 0 := fun h => by rw [h, ENNReal.div_zero hl0] at h5; exact hm (top_unique h5)
    have h6 : l (s H j) ≤ R (s H j) j * m := by
      calc _ = R (s H j) j * (l (s H j) / R (s H j) j) := (ENNReal.mul_div_cancel hRs (hRt _ _)).symm
        _ ≤ _ := mul_le_mul_right h5 _
    calc _ ≤ R (s H j) j * m + (1 - R (s H j) j) * m := add_le_add h6 le_rfl
      _ = m := by rw [← add_mul, add_tsub_cancel_of_le (hR1 _ _), one_mul]
  · refine expect_like (G.cost_meas _) measurable_const fun hP => ?_
    rw [expect, expect, lintegral_const, measure_univ, mul_one]
    exact (h1 H _ hP).trans ((add_le_add (low H (hF hP) i) le_rfl).trans (le_of_eq (by ring)))
  · rw [lc, lc]; exact mul_le_mul_right (hb _ j _) _
  · rw [lc, lc]; exact mul_le_mul_right (hb _ j _) _
  · push Not at hF
    obtain ⟨hP, h3⟩ := hF
    have h0 := mass_ne hP
    have hf : ∀ σ, expect G μ H (G.cost σ) ≤ 4 / 3 * x H σ ∧ x H σ ≤ 3 / 2 * expect G μ H (G.cost σ) := fun σ => far (h1 H σ hP) (h2 H σ hP) (h3 σ)
    refine share_like h0 (share_far (x := fun i => x H (s H i)) (fun i => hf _) ((high H (by push Not; exact h3)).2 j ⟨b H j, fun h => ?_⟩))
    rw [lc, like_lintegral h0 (meas_price G _ _)] at hj
    have h7 : expect G μ H (price G (b H j) j) = ∞ := by
      rw [pr, h, ENNReal.div_zero fun h => ?_]
      have := (hf (b H j)).2; rw [h, mul_zero] at this
      exact absurd (h3 (b H j)) (not_lt.2 (this.trans zero_le))
    change 2 * c * (mass G μ H * expect G μ H (price G (b H j) j)) ≠ ∞ at hj
    rw [h7, ENNReal.mul_top h0, ENNReal.mul_top (by simp [hc0])] at hj
    exact hj rfl

/-- **The greedy rule with errors.** Any plan whose expected loss is within `δ` of the least. -/
theorem greedy_near {g : Hist J Y → Pl} {δ : ℝ≥0∞} (hg : ∀ H σ, IsProbabilityMeasure (G.belief μ H) → expect G μ H (G.cost (g H)) ≤ expect G μ H (G.cost σ) + δ) (h : Hist J Y → Pl) (N : ℕ) :
    ∫⁻ θ, plain G g N [] θ ∂μ ≤ N * ∫⁻ θ, plain G h N [] θ ∂μ + N * δ := by
  have key : ∀ n H σ, ∫⁻ θ, G.like H θ * plain G g n H θ ∂μ ≤ ∫⁻ θ, G.like H θ * (n * (G.cost σ θ + δ)) ∂μ := fun n => by
    induction n with
    | zero => intro H σ; simp [plain, World.loss, World.total]
    | succ n ih =>
      intro H σ
      simp only [plain_succ, mul_add (G.like H _)]
      rw [lintegral_add_left (like_mul H (G.cost_meas _))]
      have h1 : ∫⁻ θ, G.like H θ * G.cost (g H) θ ∂μ ≤ ∫⁻ θ, G.like H θ * (G.cost σ θ + δ) ∂μ := expect_like (G.cost_meas _) ((G.cost_meas _).add_const _) fun hP => by
        refine (hg H σ hP).trans (le_of_eq ?_)
        simp only [expect]; rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]
      have h2 : ∫⁻ θ, G.like H θ * ∫⁻ u, plain G g n (H ++ [(G.tree (g H)).seen u]) θ ∂G.draw θ ∂μ ≤ ∫⁻ θ, G.like H θ * ∫⁻ _u, n * (G.cost σ θ + δ) ∂G.draw θ ∂μ :=
        split_le H _ (fun u u' hu => by rw [hu]) (fun u u' hu => rfl) (fun u => meas_loss n _) (fun u => ((G.cost_meas _).add_const _).const_mul _) fun u => ih _ σ
      simp only [lintegral_const, measure_univ, mul_one] at h2
      refine (add_le_add h1 h2).trans (le_of_eq ?_)
      rw [← lintegral_add_left (like_mul H ((G.cost_meas _).add_const _))]
      exact lintegral_congr fun θ => by push_cast; ring
  obtain _ | n := N
  · simp [plain, World.loss, World.total]
  have := key (n + 1) [] (h [])
  simp only [World.like, List.map_nil, List.prod_nil, one_mul] at this
  refine this.trans ?_
  rw [lintegral_const_mul _ ((G.cost_meas _).add_const _), lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one, mul_add]
  exact add_le_add (mul_le_mul_right (lintegral_mono fun θ => by rw [plain_succ]; exact le_self_add) _) le_rfl
end Use
end Target
end Bamdp
#print axioms Bamdp.Target.split_plain
#print axioms Bamdp.Target.split_learned
#print axioms Bamdp.Target.split_known
#print axioms Bamdp.Target.greedy_near
