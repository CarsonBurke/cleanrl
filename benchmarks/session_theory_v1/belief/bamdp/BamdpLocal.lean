import BamdpTarget

/-!
# What the rule cannot do without

**Drawing each action by its own predicted loss does not work.** By performance difference the loss of an episode is the sum over its visits of how much worse the action is than the best one there.
One may hope to draw each action with chance proportional to 1 / (its predicted loss there). The world `two` rules this out. Step one: a safe action that pays `ε` or a probe that
pays nothing and shows which of two worlds holds. Step two: a bet on the world, which wins with chance `1/2 + ε` or `1/2 - ε`. Actions do not affect
the state that comes next, so this is also a case of states that arrive on their own with one unknown world behind them.
A plan here is a first action and a bet, both fixed at the start of the episode.
* `pay_add_cost`: loss and pay of a plan add up to the same number for all plans and worlds, and some plan has loss 0. So the loss is best pay minus pay.
* `probe_worse`, `best_no_probe`: with the same bet after it, the probe is worse than the safe action by `ε` in both worlds, and no plan that is best for a world probes. The
  safe action has predicted loss 0 at its state whatever is believed. So drawing by 1 / (predicted loss) there never probes, nor does drawing a world and acting best for it, nor
  taking the best expected pay.
* `no_probe_unbounded`: with `n` episodes and `ε = 1 / (4 n)` every agent that never probes, with full history and any draws, loses at least `n / 4` times what an
  agent loses that probes once, and that is not 0. So no factor in states, actions and steps holds for such rules.

If the bet may react to the probe of the same episode, the first two rules still never probe, since the safe action keeps predicted loss 0 and stays best in each world. For the best
expected pay it is then a tie under even odds. This variant is not in the Lean.

This is about rules that never probe. It does not cover every rule that acts step by step, for instance one with a floor on its chances, and it says nothing against looking ahead.

**Equal shares cost the number of behaviours, also with one feature.** `Copies.shares_need_card`: one behaviour with feature 1, `K` with feature -1, a weight that is
positive with chance `1 - δ`. In one episode every rule that spends equal predicted loss on each behaviour loses at least `(K + 1) / (1 + K δ / (1 - δ))` times what the first
behaviour loses. That goes to `K + 1` as `δ` goes to 0. The weight takes two values here, it is not Gaussian. A rule that treats copies as one
escapes: `BamdpCover`, `BamdpFeature`.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Target
namespace Local

/-- First step: `inl false` is the safe action, `inl true` the probe. Second step: `inr b` bets on the world `b`. -/
abbrev Act := Bool ⊕ Bool

/-- A coin that shows `true` with chance `1/2 + ε`, or `1/2 - ε`. -/
noncomputable def coin (ε : ℝ≥0∞) (up : Bool) : Measure Bool :=
  if up then (2⁻¹ + ε) • Measure.dirac true + (2⁻¹ - ε) • Measure.dirac false else (2⁻¹ - ε) • Measure.dirac true + (2⁻¹ + ε) • Measure.dirac false

variable {ε : ℝ≥0∞}

/-- What a target shows: the safe action nothing, the probe the world, a bet whether it paid. -/
noncomputable def show' (ε : ℝ≥0∞) : Act → Bool → Measure Bool
  | .inl false, _ => Measure.dirac true
  | .inl true, θ => Measure.dirac θ
  | .inr b, θ => coin ε (b == θ)

/-- The safe action pays `ε`, the probe nothing, a bet 1 if it shows `true`. -/
noncomputable def pay (ε : ℝ≥0∞) : Act → Bool → ℝ≥0∞
  | .inl false, _ => ε
  | .inl true, _ => 0
  | .inr _, y => if y then 1 else 0

lemma coin_prob (hε : ε ≤ 2⁻¹) (up : Bool) : IsProbabilityMeasure (coin ε up) := ⟨by
  have h : (2⁻¹ + ε) + (2⁻¹ - ε) = 1 := by rw [add_assoc, add_tsub_cancel_of_le hε, ENNReal.inv_two_add_inv_two]
  cases up
  · simp [coin, add_comm (2⁻¹ - ε), h]
  · simp [coin, h]⟩

lemma show_prob (hε : ε ≤ 2⁻¹) (j : Act) (θ : Bool) : IsProbabilityMeasure (show' ε j θ) := by
  rcases j with (_ | _) | b
  · unfold show'; infer_instance
  · unfold show'; infer_instance
  · exact coin_prob hε _

/-- Loss of a plan: `ε` for the probe and `2 ε` for a bet on the wrong world. -/
noncomputable def cost (ε : ℝ≥0∞) (σ : Bool × Bool) (θ : Bool) : ℝ≥0∞ := (if σ.1 then ε else 0) + if σ.2 = θ then 0 else 2 * ε

/-- Two worlds, two steps. A plan is a first action and a bet. No action affects which state comes next. -/
noncomputable def two (hε : ε ≤ 2⁻¹) : World Bool Act Bool (Bool × Bool) where
  lik j := Kernel.ofFunOfCountable (show' ε j)
  markov j := ⟨fun θ => show_prob hε j θ⟩
  tree σ := .ask (.inl σ.1) fun _ => .ask (.inr σ.2) fun _ => .stop
  cost := cost ε
  cost_meas _ := measurable_of_countable _

/-- Both worlds equally likely. -/
noncomputable def even : Measure Bool := (2⁻¹ : ℝ≥0∞) • Measure.dirac false + (2⁻¹ : ℝ≥0∞) • Measure.dirac true

instance : IsProbabilityMeasure even := ⟨by simp [even, ENNReal.inv_two_add_inv_two]⟩

lemma even_lintegral (f : Bool → ℝ≥0∞) : ∫⁻ θ, f θ ∂even = 2⁻¹ * f false + 2⁻¹ * f true := by simp [even]

variable (hε : ε ≤ 2⁻¹)

lemma visit_eq (σ : Bool × Bool) (u : Act → Bool) : ((two hε).tree σ).visit u = {.inl σ.1, .inr σ.2} := rfl

/-- The loss is what the pay says: pay and loss of a plan add up to the same in both worlds and for all plans. -/
theorem pay_add_cost (σ : Bool × Bool) (θ : Bool) :
    ∫⁻ u, ∑ j ∈ ((two hε).tree σ).visit u, pay ε j (u j) ∂(two hε).draw θ + (two hε).cost σ θ = 2⁻¹ + 2 * ε := by
  have h1 : ∀ j, ∫⁻ u, pay ε j (u j) ∂(two hε).draw θ = ∫⁻ y, pay ε j y ∂show' ε j θ := fun j =>
    (measurePreserving_eval (fun j => (two hε).lik j θ) j).lintegral_comp (f := pay ε j) Measurable.of_discrete
  simp only [visit_eq, Finset.sum_pair (Sum.inl_ne_inr)]
  rw [lintegral_add_left Measurable.of_discrete, h1, h1]
  have h2 : 2⁻¹ - ε + 2 * ε = 2⁻¹ + ε := by rw [two_mul, ← add_assoc, tsub_add_cancel_of_le hε]
  obtain ⟨a, b⟩ := σ
  have h3 : ∫⁻ y, pay ε (.inr b) y ∂show' ε (.inr b) θ + (if b = θ then 0 else 2 * ε) = 2⁻¹ + ε := by
    by_cases hb : b = θ
    · simp [show', coin, pay, hb]
    · simp [show', coin, pay, hb, h2]
  have h4 : ∫⁻ y, pay ε (.inl a) y ∂show' ε (.inl a) θ + (if a then ε else 0) = ε := by cases a <;> simp [show', pay]
  calc _ = (∫⁻ y, pay ε (.inl a) y ∂show' ε (.inl a) θ + (if a then ε else 0)) + (∫⁻ y, pay ε (.inr b) y ∂show' ε (.inr b) θ + (if b = θ then 0 else 2 * ε)) := by
        change _ + _ + ((if a then ε else 0) + if b = θ then 0 else 2 * ε) = _
        exact add_add_add_comm _ _ _ _
    _ = _ := by rw [h3, h4]; ring

/-- In every world the probe is worse than the safe action by `ε`, with the same bet after it. -/
theorem probe_worse (b θ : Bool) : (two hε).cost (true, b) θ = (two hε).cost (false, b) θ + ε := by
  change cost ε _ _ = cost ε _ _ + ε; simp [cost, add_comm]

/-- So a plan that is best for some world never probes. -/
theorem best_no_probe (h0 : ε ≠ 0) {σ : Bool × Bool} {θ : Bool} (h : (two hε).cost σ θ = 0) : σ.1 = false := by
  change cost ε _ _ = 0 at h
  by_contra h1
  simp [cost, h1, h0] at h

variable {I : Type*} [Fintype I]

/-- A bet that shows `y`, after the safe action. -/
def after (y : Bool) : Act → Bool | .inl _ => true | .inr _ => y

lemma odds_after (b y θ : Bool) : odds (two hε) (((two hε).tree (false, b)).seen (after y)) θ = coin ε (b == θ) {y} := by
  rw [odds, Fintype.prod_sum_type, Fintype.prod_bool, Fintype.prod_bool]
  have hs : ∀ j, ((two hε).tree (false, b)).seen (after y) j = if j = .inl false ∨ j = .inr b then some (after y j) else none := fun j => by
    unfold Tree.seen; simp [visit_eq]
  have e : ∀ j θ, (two hε).lik j θ = show' ε j θ := fun _ _ => rfl
  simp only [hs, e]
  cases b <;> simp [show', after]

lemma coin_ge (up y : Bool) : 2⁻¹ - ε ≤ coin ε up {y} := by
  have h : 2⁻¹ - ε ≤ 2⁻¹ + ε := tsub_le_self.trans le_self_add
  cases up <;> cases y <;> simp [coin, h] <;> exact h

/-- An agent that never probes keeps losing on wrong bets. -/
lemma blind_loss {w : Hist Act Bool → I → ℝ≥0∞} {s : Hist Act Bool → I → Bool × Bool} (hw : ∀ H, ∑ i, w H i = 1) (hs : ∀ H i, (s H i).1 = false) :
    ∀ n H, 2 * ε * (∑ k ∈ Finset.range n, (2 * (2⁻¹ - ε)) ^ k) * min ((two hε).like H false) ((two hε).like H true) ≤
      (two hε).like H false * (two hε).loss w s n H false + (two hε).like H true * (two hε).loss w s n H true := by
  intro n
  induction n with
  | zero => intro H; simp
  | succ n ih =>
    intro H
    set a := (two hε).like H
    set κ := 2 * (2⁻¹ - ε)
    set S := ∑ k ∈ Finset.range n, κ ^ k
    have key : ∀ i, 2 * ε * (∑ k ∈ Finset.range (n + 1), κ ^ k) * min (a false) (a true) ≤
        a false * (cost ε (s H i) false + ∫⁻ u, (two hε).loss w s n (H ++ [((two hε).tree (s H i)).seen u]) false ∂(two hε).draw false) +
        a true * (cost ε (s H i) true + ∫⁻ u, (two hε).loss w s n (H ++ [((two hε).tree (s H i)).seen u]) true ∂(two hε).draw true) := fun i => by
      obtain ⟨b, hb⟩ : ∃ b, s H i = (false, b) := ⟨(s H i).2, Prod.ext (hs H i) rfl⟩
      rw [hb]
      set t := (two hε).tree (false, b)
      have h1 : ∀ θ, ∑ y, odds (two hε) (t.seen (after y)) θ * (two hε).loss w s n (H ++ [t.seen (after y)]) θ ≤
          ∫⁻ u, (two hε).loss w s n (H ++ [t.seen u]) θ ∂(two hε).draw θ := fun θ => by
        rw [split t (g := fun u => (two hε).loss w s n (H ++ [t.seen u]) θ) (fun u u' hu => by simp only [hu]) θ]
        simp only [rep_seen]
        have hinj : Function.Injective fun y : Bool => (⟨t.seen (after y), after y, rfl⟩ : Set.range t.seen) := fun y y' h => by
          have h2 := (visit_of_seen (Subtype.ext_iff.1 h)).2 (.inr b) (by simp [t, visit_eq])
          exact h2
        refine le_trans (le_of_eq ?_) (ENNReal.sum_le_tsum (Finset.univ.map ⟨_, hinj⟩))
        rw [Finset.sum_map]; rfl
      have h2 : ∀ y, 2 * ε * S * ((2⁻¹ - ε) * min (a false) (a true)) ≤ a false * (odds (two hε) (t.seen (after y)) false * (two hε).loss w s n (H ++ [t.seen (after y)]) false) +
          a true * (odds (two hε) (t.seen (after y)) true * (two hε).loss w s n (H ++ [t.seen (after y)]) true) := fun y => by
        have h3 := ih (H ++ [t.seen (after y)])
        rw [like_append, like_append] at h3
        rw [← mul_assoc (a false), ← mul_assoc (a true)]
        refine le_trans (mul_le_mul_right (le_min ?_ ?_) _) h3
        · rw [mul_comm]; exact mul_le_mul' (min_le_left _ _) (by rw [odds_after]; exact coin_ge _ _)
        · rw [mul_comm]; exact mul_le_mul' (min_le_right _ _) (by rw [odds_after]; exact coin_ge _ _)
      have h4 : 2 * ε * min (a false) (a true) ≤ a false * cost ε (false, b) false + a true * cost ε (false, b) true := by
        cases b
        · simp only [cost]; simp; rw [mul_comm (a true)]; exact mul_le_mul_right (min_le_right _ _) _
        · simp only [cost]; simp; rw [mul_comm (a false)]; exact mul_le_mul_right (min_le_left _ _) _
      calc _ = 2 * ε * min (a false) (a true) + ∑ _y : Bool, 2 * ε * S * ((2⁻¹ - ε) * min (a false) (a true)) := by
            rw [Finset.sum_range_succ', pow_zero]
            simp only [pow_succ, ← Finset.sum_mul, Finset.sum_const, Finset.card_univ, Fintype.card_bool, nsmul_eq_mul]
            push_cast; ring
        _ ≤ (a false * cost ε (false, b) false + a true * cost ε (false, b) true) + (a false * ∫⁻ u, (two hε).loss w s n (H ++ [t.seen u]) false ∂(two hε).draw false +
              a true * ∫⁻ u, (two hε).loss w s n (H ++ [t.seen u]) true ∂(two hε).draw true) := by
            refine add_le_add h4 ((Finset.sum_le_sum fun y _ => h2 y).trans ?_)
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
            exact add_le_add (mul_le_mul_right (h1 _) _) (mul_le_mul_right (h1 _) _)
        _ = _ := by ring
    have e : ∀ θ, a θ * (two hε).loss w s (n + 1) H θ = ∑ i, w H i * (a θ * (cost ε (s H i) θ + ∫⁻ u, (two hε).loss w s n (H ++ [((two hε).tree (s H i)).seen u]) θ ∂(two hε).draw θ)) := fun θ => by
      simp only [World.loss, World.total]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [lintegral_add_left Measurable.of_discrete, lintegral_const, measure_univ, mul_one, mul_left_comm]; rfl
    rw [e, e, ← Finset.sum_add_distrib]
    calc _ = ∑ i, w H i * (2 * ε * (∑ k ∈ Finset.range (n + 1), κ ^ k) * min (a false) (a true)) := by rw [← Finset.sum_mul, hw, one_mul]
      _ ≤ _ := Finset.sum_le_sum fun i _ => by rw [← mul_add]; exact mul_le_mul_right (key i) _

/-- Probe once, then bet on the world seen. -/
noncomputable def look1 : Hist Act Bool → Bool × Bool
  | [] => (true, true)
  | o :: _ => (false, (o (.inl true)).getD true)

lemma look1_known (θ : Bool) (o : Act → Option Bool) (ho : o (.inl true) = some θ) : ∀ n H, plain (two hε) look1 n (o :: H) θ = 0
  | 0, _ => rfl
  | n + 1, H => by
    have h1 : ∀ u, plain (two hε) look1 n (o :: (H ++ [((two hε).tree (look1 (o :: H))).seen u])) θ = 0 := fun u => look1_known θ o ho n _
    have h2 : (two hε).cost (look1 (o :: H)) θ = 0 := by change cost ε _ _ = 0; simp [cost, look1, ho]
    simp only [plain, World.loss] at h1 ⊢
    simp [World.total, h1, h2]

lemma look1_loss (n : ℕ) (θ : Bool) : plain (two hε) look1 n [] θ ≤ ε + if true = θ then 0 else 2 * ε := by
  cases n with
  | zero => exact zero_le
  | succ n =>
    have h1 : ∫⁻ u, plain (two hε) look1 n [((two hε).tree (true, true)).seen u] θ ∂(two hε).draw θ = 0 := by
      have h2 : ∀ᵐ u ∂(two hε).draw θ, u (.inl true) = θ := by
        have h3 := (measurePreserving_eval (fun j => (two hε).lik j θ) (.inl true)).quasiMeasurePreserving.ae (p := fun y => y = θ)
          (show ∀ᵐ y ∂(Measure.dirac θ : Measure Bool), y = θ by simp [ae_dirac_eq])
        exact h3
      rw [lintegral_congr_ae (g := fun _ => 0), lintegral_zero]
      filter_upwards [h2] with u hu
      exact look1_known hε θ _ (by rw [Tree.seen_mem (by simp [visit_eq]), hu]) n []
    simp only [plain, World.loss] at h1 ⊢
    simp only [World.total, Finset.univ_unique, Finset.sum_singleton, one_mul]
    rw [lintegral_add_left Measurable.of_discrete]
    have h4 : look1 [] = (true, true) := rfl
    simp only [h4, List.nil_append, h1, lintegral_const, measure_univ, mul_one, add_zero]
    exact le_of_eq (by change cost ε _ _ = _; simp [cost])

lemma no_probe_core {n : ℕ} (hn : 1 ≤ n) (he : ε = (4 * (n : ℝ≥0∞))⁻¹) {w : Hist Act Bool → I → ℝ≥0∞} {s : Hist Act Bool → I → Bool × Bool}
    (hw : ∀ H, ∑ i, w H i = 1) (hs : ∀ H i, (s H i).1 = false) :
    n / 4 * ∫⁻ θ, plain (two hε) look1 n [] θ ∂even ≤ ∫⁻ θ, (two hε).loss w s n [] θ ∂even ∧ ∫⁻ θ, plain (two hε) look1 n [] θ ∂even ≤ 2 * ε := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  set x : ℝ := (4 * (n : ℝ))⁻¹ with hx
  have hx0 : 0 < x := by positivity
  have hnx : (n : ℝ) * x = 1 / 4 := by rw [hx]; field_simp
  have hex : ε = ENNReal.ofReal x := by
    rw [he, hx, ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_natCast]; norm_num
  have hk : 2 * (2⁻¹ - ε) = ENNReal.ofReal (1 - 2 * x) := by
    have h2 : (2⁻¹ : ℝ≥0∞) = ENNReal.ofReal (1 / 2) := by rw [one_div, ENNReal.ofReal_inv_of_pos (by norm_num)]; norm_num
    rw [h2, hex, ← ENNReal.ofReal_sub _ hx0.le, show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by norm_num, ← ENNReal.ofReal_mul (by norm_num)]; congr 1; ring
  have hx1 : x ≤ 1 / 4 := by
    have h1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
    nlinarith
  have hpow : ∀ k ∈ Finset.range n, (2⁻¹ : ℝ≥0∞) ≤ (2 * (2⁻¹ - ε)) ^ k := fun k hk' => by
    have h1 : (k : ℝ) ≤ n := by exact_mod_cast (Finset.mem_range.1 hk').le
    have h3 := one_add_mul_le_pow (a := -(2 * x)) (by linarith) k
    rw [hk, ← ENNReal.ofReal_pow (by linarith), show (2⁻¹ : ℝ≥0∞) = ENNReal.ofReal 2⁻¹ by rw [ENNReal.ofReal_inv_of_pos (by norm_num)]; norm_num]
    refine ENNReal.ofReal_le_ofReal (le_trans ?_ (h3.trans (le_of_eq (by ring))))
    nlinarith
  have hS : (n : ℝ≥0∞) * 2⁻¹ ≤ ∑ k ∈ Finset.range n, (2 * (2⁻¹ - ε)) ^ k := by
    have := Finset.card_nsmul_le_sum _ _ _ hpow
    rwa [Finset.card_range, nsmul_eq_mul] at this
  have hgood : ∫⁻ θ, plain (two hε) look1 n [] θ ∂even ≤ 2 * ε := by
    rw [even_lintegral]
    calc _ ≤ 2⁻¹ * (ε + 2 * ε) + 2⁻¹ * ε := add_le_add (mul_le_mul_right ((look1_loss hε n false).trans (by simp)) _) (mul_le_mul_right ((look1_loss hε n true).trans (by simp)) _)
      _ = (2⁻¹ * 2) * (2 * ε) := by ring
      _ = 2 * ε := by rw [ENNReal.inv_mul_cancel (by norm_num) (by norm_num), one_mul]
  refine ⟨?_, hgood⟩
  have hb := blind_loss hε hw hs n []
  have hl : ∀ θ, (two hε).like [] θ = 1 := fun _ => rfl
  simp only [hl, min_self, one_mul, mul_one] at hb
  rw [even_lintegral (fun θ => (two hε).loss w s n [] θ), ← mul_add]
  calc _ ≤ (n : ℝ≥0∞) / 4 * (2 * ε) := mul_le_mul_right hgood _
    _ = 2⁻¹ * (2 * ε * (n * 2⁻¹)) := by
        have h4 : (4 : ℝ≥0∞)⁻¹ = 2⁻¹ * 2⁻¹ := by rw [← ENNReal.mul_inv (by norm_num) (by norm_num)]; norm_num
        rw [div_eq_mul_inv, h4]; ring
    _ ≤ _ := mul_le_mul_right ((mul_le_mul_right hS _).trans hb) _

/-- What an agent would do with chance 0 does not matter. -/
lemma loss_swap {w : Hist Act Bool → I → ℝ≥0∞} {s s' : Hist Act Bool → I → Bool × Bool} (h : ∀ H i, w H i ≠ 0 → s H i = s' H i) :
    ∀ n H θ, (two hε).loss w s n H θ = (two hε).loss w s' n H θ
  | 0, _, _ => rfl
  | n + 1, H, θ => by
    have ih := loss_swap h n
    simp only [World.loss, World.total] at ih ⊢
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases h0 : w H i = 0
    · simp [h0]
    · rw [h H i h0]; simp only [ih]

lemma look1_pos {n : ℕ} (hn : 1 ≤ n) (h0 : ε ≠ 0) : 0 < ∫⁻ θ, plain (two hε) look1 n [] θ ∂even := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.one_le_iff_ne_zero.1 hn)
  have h : ∀ θ, ε ≤ plain (two hε) look1 (m + 1) [] θ := fun θ => by
    simp only [plain, World.loss, World.total, Finset.univ_unique, Finset.sum_singleton, one_mul]
    rw [lintegral_add_left Measurable.of_discrete, lintegral_const, measure_univ, mul_one]
    refine le_trans ?_ le_self_add
    change ε ≤ cost ε (true, true) θ
    simp [cost]
  calc 0 < ε := pos_iff_ne_zero.2 h0
    _ = ∫⁻ _, ε ∂even := by rw [lintegral_const, measure_univ, mul_one]
    _ ≤ _ := lintegral_mono h

/-- With `n` episodes and `ε = 1 / (4 n)`, every agent whose chance of a probe is 0 after every history loses at least `n / 4` times what one probe at the
start and right bets lose. That loss is above 0 and at most `2 ε`. -/
theorem no_probe_unbounded {n : ℕ} (hn : 1 ≤ n) (he : ε = (4 * (n : ℝ≥0∞))⁻¹) {w : Hist Act Bool → I → ℝ≥0∞} {s : Hist Act Bool → I → Bool × Bool}
    (hw : ∀ H, ∑ i, w H i = 1) (hs : ∀ H i, w H i ≠ 0 → (s H i).1 = false) :
    n / 4 * ∫⁻ θ, plain (two hε) look1 n [] θ ∂even ≤ ∫⁻ θ, (two hε).loss w s n [] θ ∂even ∧
      0 < ∫⁻ θ, plain (two hε) look1 n [] θ ∂even ∧ ∫⁻ θ, plain (two hε) look1 n [] θ ∂even ≤ 2 * ε := by
  set s' : Hist Act Bool → I → Bool × Bool := fun H i => if w H i = 0 then (false, true) else s H i with hs'
  have h := no_probe_core hε hn he (w := w) (s := s') hw (fun H i => by simp only [hs']; split_ifs with h0; exacts [rfl, hs H i h0])
  have e : ∀ θ, (two hε).loss w s n [] θ = (two hε).loss w s' n [] θ := loss_swap hε (fun H i h0 => by simp only [hs', if_neg h0]) n []
  refine ⟨by simpa only [e] using h.1, look1_pos hε hn ?_, h.2⟩
  rw [he]; exact ENNReal.inv_ne_zero.2 (ENNReal.mul_ne_top (by norm_num) (ENNReal.natCast_ne_top n))

end Local

/-! ### Equal shares cost the number of behaviours, also with one feature -/

namespace Copies
variable {K : ℕ}

/-- One feature: 1 for the first behaviour, -1 for the `K` others. -/
def feat (a : Fin (K + 1)) : ℝ := if a = 0 then 1 else -1

/-- The one unknown weight. -/
noncomputable def wt (θ : Bool) : ℝ := if θ then 1 / 2 else -1 / 2

/-- Behaviour `a` pays `feat a * wt θ` on average. The best pays 1/2 in both worlds. -/
noncomputable def cost (a : Fin (K + 1)) (θ : Bool) : ℝ≥0∞ := ENNReal.ofReal (1 / 2 - feat a * wt θ)

/-- The weight is positive with chance `1 - δ`. -/
noncomputable def prior (δ : ℝ≥0∞) : Measure Bool := (1 - δ) • Measure.dirac true + δ • Measure.dirac false

lemma cost_eq (a : Fin (K + 1)) (θ : Bool) : cost a θ = if (a = 0 ↔ θ = true) then 0 else 1 := by
  unfold cost feat wt
  by_cases ha : a = 0 <;> cases θ <;> simp [ha] <;> norm_num

/-- `K + 1` behaviours, each with its own outcome `lik a`. -/
noncomputable def world (K : ℕ) {Y : Type*} [MeasurableSpace Y] (lik : Fin (K + 1) → Kernel Bool Y) [∀ a, IsMarkovKernel (lik a)] : World Bool (Fin (K + 1)) Y (Fin (K + 1)) :=
  tries lik id cost fun _ => measurable_of_countable _

variable {Y : Type*} [MeasurableSpace Y] [MeasurableSingletonClass Y] [Countable Y] [Inhabited Y] {lik : Fin (K + 1) → Kernel Bool Y} [∀ a, IsMarkovKernel (lik a)] {δ : ℝ≥0∞}

lemma prior_lintegral (f : Bool → ℝ≥0∞) : ∫⁻ θ, f θ ∂prior δ = (1 - δ) * f true + δ * f false := by simp [prior]

lemma prior_prob (h1 : δ < 1) : IsProbabilityMeasure (prior δ) := ⟨by simp [prior, tsub_add_cancel_of_le h1.le]⟩

/-- In one episode every rule with equal shares loses at least `(K + 1) / (1 + K δ / (1 - δ))` times what the first behaviour loses. As `δ` goes to 0 that
factor goes to `K + 1`, the number of behaviours, with one feature. -/
theorem shares_need_card (h0 : δ ≠ 0) (h1 : δ < 1) (D : Draw (world K lik) (Fintype.card (Fin (K + 1)))) :
    ((K + 1 : ℕ) : ℝ≥0∞) * ∫⁻ θ, plain (world K lik) (fun _ => 0) 1 [] θ ∂prior δ ≤ (1 + K * (δ / (1 - δ))) * ∫⁻ θ, D.loss (prior δ) 1 [] θ ∂prior δ := by
  have hP := prior_prob h1
  have hd : 1 - δ ≠ 0 := (tsub_pos_of_lt h1).ne'
  have hdt : 1 - δ ≠ ∞ := ENNReal.sub_ne_top ENNReal.one_ne_top
  have hδt : δ ≠ ∞ := (h1.trans ENNReal.one_lt_top).ne
  set l : Fin (K + 1) → ℝ≥0∞ := fun a => if a = 0 then δ else 1 - δ with hl
  have hlp : ∀ a, ∫⁻ θ, cost a θ ∂prior δ = l a := fun a => by
    rw [prior_lintegral]; by_cases ha : a = 0 <;> simp [cost_eq, ha, hl]
  have hl0 : ∀ a, l a ≠ 0 := fun a => by simp only [hl]; split_ifs <;> assumption
  have hlt : ∀ a, l a ≠ ∞ := fun a => by simp only [hl]; split_ifs <;> assumption
  have hreach : ∀ a j θ, (world K lik).reach a j θ = if j = a then 1 else 0 := fun a j θ => by
    have hv : ∀ u, ((world K lik).tree a).visit u = {a} := fun u => rfl
    unfold World.reach; simp only [hv, Finset.mem_singleton]
    by_cases h : j = a <;> simp [h]
  have h3 : ∀ j, ∫⁻ θ, price (world K lik) j j θ ∂prior δ = l j := fun j => by
    rw [← hlp]; refine lintegral_congr fun θ => ?_
    simp [price, hreach]; rfl
  have hs : ∀ j, D.s (prior δ) j = j := fun j => by
    by_contra hne
    have h2 := D.best (prior δ) j j
    rw [h3, prior_lintegral] at h2
    have h4 : ∀ θ, price (world K lik) (D.s (prior δ) j) j θ = cost (D.s (prior δ) j) θ / 0 := fun θ => by
      simp only [price, hreach, if_neg (Ne.symm hne)]; rfl
    refine hlt j (top_le_iff.1 (le_trans ?_ h2))
    rw [h4, h4]
    by_cases ha : D.s (prior δ) j = 0
    · simp [cost_eq, ha, ENNReal.div_zero, h0]
    · simp [cost_eq, ha, ENNReal.div_zero, hd]
  set x : Fin (K + 1) → ℝ≥0∞ := fun i => D.p (prior δ) i * l i
  set L := ∑ i, x i with hLd
  have hpt : ∀ i, D.p (prior δ) i ≤ 1 := fun i => by rw [← D.sum (prior δ)]; exact Finset.single_le_sum (fun _ _ => zero_le) (Finset.mem_univ i)
  have hLt : L ≠ ∞ := ENNReal.sum_ne_top.2 fun i _ => ENNReal.mul_ne_top ((hpt i).trans_lt ENNReal.one_lt_top).ne (hlt i)
  have hsh : ∀ j, L ≤ (K + 1 : ℕ) * x j := fun j => by
    have h2 := D.share (prior δ) j (by rw [hs, h3]; exact hlt j)
    simp only [hs] at h2
    have e : ∀ i, ∫⁻ θ, (world K lik).cost i θ ∂prior δ = l i := hlp
    simpa only [e, Fintype.card_fin] using h2
  have hx : ∀ j, (K + 1 : ℕ) * x j ≤ L := fun j => by
    have h2 : (K + 1 : ℕ) * x j + K * L ≤ L + K * L := by
      calc _ ≤ (K + 1 : ℕ) * x j + ∑ i ∈ Finset.univ.erase j, (K + 1 : ℕ) * x i := by
            refine add_le_add le_rfl ?_
            have := Finset.card_nsmul_le_sum (Finset.univ.erase j) (fun i => ((K + 1 : ℕ) : ℝ≥0∞) * x i) L fun i _ => hsh i
            rwa [Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.add_sub_cancel] at this
        _ = (K + 1 : ℕ) * L := by rw [Finset.add_sum_erase _ (fun i => ((K + 1 : ℕ) : ℝ≥0∞) * x i) (Finset.mem_univ j), hLd, Finset.mul_sum]
        _ = _ := by push_cast; ring
    exact (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) hLt)).1 h2
  have hb : (world K lik).belief (prior δ) [] = prior δ := by
    have e : (world K lik).like [] = fun _ => 1 := rfl
    rw [World.belief, e, withDensity_const, one_smul, measure_univ, inv_one, one_smul]
  have hloss : ∫⁻ θ, D.loss (prior δ) 1 [] θ ∂prior δ = L := by
    have e : ∀ θ, D.loss (prior δ) 1 [] θ = ∑ i, D.p (prior δ) i * cost i θ := fun θ => by
      simp only [Draw.loss, World.loss, World.total, hb, hs, add_zero, lintegral_const, measure_univ, mul_one]; rfl
    simp only [e]
    rw [lintegral_finsetSum _ fun _ _ => Measurable.of_discrete]
    exact Finset.sum_congr rfl fun i _ => by rw [lintegral_const_mul _ Measurable.of_discrete, hlp]
  have hzero : ∫⁻ θ, plain (world K lik) (fun _ => 0) 1 [] θ ∂prior δ = δ := by
    have e : ∀ θ, plain (world K lik) (fun _ => 0) 1 [] θ = cost (K := K) 0 θ := fun θ => by simp [plain, World.loss, World.total]; rfl
    simp only [e, hlp]; simp [hl]
  rw [hloss, hzero]
  have h5 : ((K + 1 : ℕ) : ℝ≥0∞) ≤ L * (δ⁻¹ + K * (1 - δ)⁻¹) := by
    calc ((K + 1 : ℕ) : ℝ≥0∞) = ∑ i, (K + 1 : ℕ) * D.p (prior δ) i := by rw [← Finset.mul_sum, D.sum, mul_one]
      _ ≤ ∑ i, L * (l i)⁻¹ := Finset.sum_le_sum fun i _ => by
          rw [← div_eq_mul_inv, ENNReal.le_div_iff_mul_le (Or.inl (hl0 i)) (Or.inl (hlt i)), mul_assoc]; exact hx i
      _ = _ := by rw [← Finset.mul_sum, Fin.sum_univ_succ]; simp [hl, Fin.succ_ne_zero]
  calc _ ≤ L * (δ⁻¹ + K * (1 - δ)⁻¹) * δ := mul_le_mul_left h5 _
    _ = L * (δ⁻¹ * δ + K * (δ / (1 - δ))) := by rw [div_eq_mul_inv]; ring
    _ = _ := by rw [ENNReal.inv_mul_cancel h0 hδt, mul_comm]

end Copies
end Target
end Bamdp

#print axioms Bamdp.Target.Local.pay_add_cost
#print axioms Bamdp.Target.Local.probe_worse
#print axioms Bamdp.Target.Local.best_no_probe
#print axioms Bamdp.Target.Local.no_probe_unbounded
#print axioms Bamdp.Target.Copies.shares_need_card
