import BamdpRate
import BamdpShaping

/-!
# Acting on a lossy memory

The agent keeps `(P', S')`, written by the same KDA step but with part of the coverage thrown away after each write. Its rule adds
`t / 2` times the variance read from `P'` to the pay read from `S'`. The exact belief `(P, S)` is only used to judge it.

1. `lossy_priced`: what the errors of the memory may be for the rule to stay priced in the sense of `BamdpRate`. A constant price
   cannot hold for a lossy memory at every state it reaches (`no_constant_price`).
2. `owed_loss`: so the price may depend on the memory, and the loss is its expected sum along the agent's own path, plus the room.
3. `lossy_loss`: for any lossy write that sum is finite, with the readout error as the price, and at most linear in life.
4. `overlap_loss`, `mostly_own_rate`: for the diagonal write the loss is `N ^ ((1 + κ) / 2) log N`, with `κ` proportional to the overlap
   between behaviours. `diagonal_loss` is the case without shared features.
5. `diagonal_loses_linearly`, `slip_grows_linearly`, `low_rank_loses_linearly`: with full overlap, or a memory that misses a direction,
   both the error and the loss can grow in proportion to `N`, for any weight on the bonus.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Gaussian

variable {k m S A : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [MeasurableSpace S] [MeasurableSpace A]
  [Nonempty k] [Fintype A] [Nonempty A] [MeasurableSingletonClass A]

/-! ### Errors of the memory that keep the rule priced -/

section Priced

variable {x : A → k → ℝ} {j0 : m} {z : Mem S k m} {mean' var' : A → ℝ} {g : A} {t α β e1 e2 e3 b v : ℝ}

/-- **The one-step condition from a lossy memory.** `mean'` and `var'` are what the memory predicts. If means are off by at most `e1`,
and variances are between `α` times and `β` times the exact ones up to `e3` below and `e2` above, then the rule is priced, with
`c = 2 e1 + t (e2 + e3) / 2 + (log |A| + 1) / (α t)` and `lam = β t (v + b) / 2`. The upper bound on `var'` is needed only at the
behaviour chosen. The lower bound is needed at all of them. -/
theorem lossy_priced (ht : 0 < t) (hα : 0 < α) (hβ : 0 ≤ β) (hv : 0 < v) (hm : ∀ a, |mean' a - paid x j0 z a| ≤ e1)
    (hlo : ∀ a, α * var x z a ≤ var' a + e3) (hhi : var' g ≤ β * var x z g + e2) (hb : var x z g ≤ b)
    (hg : ∀ a, mean' a + t / 2 * var' a ≤ mean' g + t / 2 * var' g) :
    best x j0 z - paid x j0 z g ≤ (2 * e1 + t / 2 * (e2 + e3) + (Real.log (Fintype.card A) + 1) / (α * t))
      + β * (t / 2) * (v + b) * Real.log (1 + var x z g / v) := by
  have ht2 := half_pos ht
  have h := best_le x j0 z (mul_pos hα ht) (U := paid x j0 z g + 2 * e1 + t / 2 * (β * var x z g + e2) + t / 2 * e3) fun a => by
    have h1 := (abs_le.1 (hm a)).1
    have h2 := (abs_le.1 (hm g)).2
    have h3 := mul_le_mul_of_nonneg_left (hlo a) ht2.le
    have h4 := mul_le_mul_of_nonneg_left hhi ht2.le
    have e : α * t / 2 * var x z a = t / 2 * (α * var x z a) := by ring
    rw [e]
    linarith [hg a]
  have h5 := mul_le_mul_of_nonneg_left (var_le_log hv (var_nonneg x z g) hb) (mul_nonneg hβ ht2.le)
  linarith

/-- The same when the error of each mean is up to `√Ψ` posterior standard deviations. It costs only `2 Ψ / (α t)`, the same
shape as `log |A| / t`. -/
theorem lossy_priced_sd {Ψ : ℝ} (hΨ : 0 ≤ Ψ) (ht : 0 < t) (hα : 0 < α) (hβ : 0 ≤ β) (hv : 0 < v)
    (hm : ∀ a, (mean' a - paid x j0 z a) ^ 2 ≤ Ψ * var x z a)
    (hlo : ∀ a, α * var x z a ≤ var' a) (hhi : var' g ≤ β * var x z g) (hb : var x z g ≤ b)
    (hg : ∀ a, mean' a + t / 2 * var' a ≤ mean' g + t / 2 * var' g) :
    best x j0 z - paid x j0 z g ≤ 2 * (Real.log (Fintype.card A) + 1) / (α * t)
      + (β + α / 2) * (t / 2) * (v + b) * Real.log (1 + var x z g / v) + 2 / (α * t) * Ψ := by
  have ht2 := half_pos ht
  have hat := mul_pos hα ht
  have amgm : ∀ a, |mean' a - paid x j0 z a| ≤ Ψ / (α * t) + α * t / 4 * var x z a := fun a => by
    have hs := var_nonneg x z a
    refine abs_le_of_sq_le_sq ((hm a).trans ?_) ?_
    · have : (Ψ / (α * t) + α * t / 4 * var x z a) ^ 2 - Ψ * var x z a = (Ψ / (α * t) - α * t / 4 * var x z a) ^ 2 := by
        field_simp; ring
      nlinarith [sq_nonneg (Ψ / (α * t) - α * t / 4 * var x z a)]
    · positivity
  have h := best_le x j0 z (half_pos hat)
    (U := paid x j0 z g + 2 * (Ψ / (α * t)) + α * t / 4 * var x z g + t / 2 * (β * var x z g)) fun a => by
      have h1 := (abs_le.1 (amgm a)).1
      have h2 := (abs_le.1 (amgm g)).2
      have h3 := mul_le_mul_of_nonneg_left (hlo a) ht2.le
      have h4 := mul_le_mul_of_nonneg_left hhi ht2.le
      have e : α * t / 2 / 2 * var x z a = t / 2 * (α * var x z a) - α * t / 4 * var x z a := by ring
      rw [e]
      linarith [hg a]
  have h5 := mul_le_mul_of_nonneg_left (var_le_log hv (var_nonneg x z g) hb) (by positivity : 0 ≤ (β + α / 2) * (t / 2))
  have e1 : (Real.log (Fintype.card A) + 1) / (α * t / 2) = 2 * (Real.log (Fintype.card A) + 1) / (α * t) := by field_simp
  have e2 : 2 / (α * t) * Ψ = 2 * (Ψ / (α * t)) := by ring
  rw [e1] at h
  rw [e2]
  linarith

end Priced

/-! ### Accounting when the price depends on the memory

`BamdpRate.priced_loss` asks for one constant that prices the rule at every memory it can reach. A lossy memory has none: its readout
errors are linear in the outcomes, which have no bound (`no_constant_price` below). So the price is a function of the memory here,
and what enters the loss is its expected sum along the agent's own path. -/

section Drift

variable {x : A → k → ℝ} {j0 : m} {G : Setup S A k m} {B L c lam η C : ℝ} {g : ℕ → Mem S k m → A} {Inv : Mem S k m → Prop}
  {Ψ : Mem S k m → ℝ} {e E : ℕ → Mem S k m → ℝ}

lemma mean_meas {Θ S Z O A : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] [MeasurableSpace O] [MeasurableSpace A]
    {ν : Measure Θ} {μ : Measure O} [SFinite μ] (D : DensityModel ν μ S Z A) {f : Z → ℝ} (hf : Measurable f) {a : Z → A}
    (ha : Measurable a) : Measurable fun z => ∫ o, f (D.upd z (a z) o) * D.pred z (a z) o ∂μ := by
  have hq : Measurable fun p : Z × O => ((p.1, a p.1), p.2) := (measurable_fst.prodMk (ha.comp measurable_fst)).prodMk measurable_snd
  have h1 : Measurable fun p : Z × O => f (D.upd p.1 (a p.1) p.2) := hf.comp (D.upd_meas.comp hq)
  have h2 : Measurable fun p : Z × O => D.pred p.1 (a p.1) p.2 := D.pred_meas.comp hq
  exact (h1.mul h2).stronglyMeasurable.integral_prod_right'.measurable

/-- The expected sum of `e` over the next `n` episodes of the agent's own play, under its exact belief. -/
noncomputable def owed (G : Setup S A k m) (g : ℕ → Mem S k m → A) (e : ℕ → Mem S k m → ℝ) : ℕ → Mem S k m → ℝ
  | 0, _ => 0
  | n + 1, z => e (n + 1) z + ∫ y, owed G g e n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y

lemma owed_meas (he : ∀ n, Measurable (e n)) (hg : ∀ n, Measurable (g n)) (n : ℕ) : Measurable (owed G g e n) := by
  induction n with
  | zero => exact measurable_const
  | succ n ih => exact (he (n + 1)).add (mean_meas (model G) ih (hg (n + 1)))

lemma owed_nonneg (he : ∀ n z, Inv z → 0 ≤ e n z) (hInv : ∀ n z y, Inv z → Inv ((model G).upd z (g n z) y)) :
    ∀ n z, Inv z → 0 ≤ owed G g e n z
  | 0, _, _ => le_rfl
  | n + 1, z, hz => add_nonneg (he _ _ hz)
      (integral_nonneg fun y => mul_nonneg (owed_nonneg he hInv n _ (hInv _ z y hz)) ((model G).pred_nonneg _ _ _))

/-- To bound the sum it is enough to find `E` that covers one step and what is left after it. Then the averages are finite too. -/
theorem owed_le (he : ∀ n, Measurable (e n)) (he0 : ∀ n z, Inv z → 0 ≤ e n z) (hg : ∀ n, Measurable (g n))
    (hInv : ∀ n z y, Inv z → Inv ((model G).upd z (g n z) y)) (hE0 : ∀ z, Inv z → 0 ≤ E 0 z)
    (hE : ∀ n z, Inv z → Integrable (fun y => E n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y) ∧
      e (n + 1) z + ∫ y, E n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y ≤ E (n + 1) z) :
    ∀ n z, Inv z → owed G g e n z ≤ E n z ∧
      Integrable fun y => owed G g e n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y := by
  have hi : ∀ n, (∀ z, Inv z → owed G g e n z ≤ E n z) → ∀ z, Inv z →
      Integrable fun y => owed G g e n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y := fun n h z hz => by
    have ho := owed_meas (G := G) he hg n
    refine (hE n z hz).1.mono' ((ho.comp ((model G).upd_meas' z _)).mul
      ((model G).pred_meas' z _)).aestronglyMeasurable (Filter.Eventually.of_forall fun y => ?_)
    rw [Real.norm_of_nonneg (mul_nonneg (owed_nonneg he0 hInv _ _ (hInv _ z y hz)) ((model G).pred_nonneg _ _ _))]
    exact mul_le_mul_of_nonneg_right (h _ (hInv _ z y hz)) ((model G).pred_nonneg _ _ _)
  have h : ∀ n z, Inv z → owed G g e n z ≤ E n z := by
    intro n
    induction n with
    | zero => exact hE0
    | succ n ih =>
      intro z hz
      refine le_trans ?_ (hE n z hz).2
      refine add_le_add_right (integral_mono (hi n ih z hz) (hE n z hz).1 fun y => ?_) (e (n + 1) z)
      exact mul_le_mul_of_nonneg_right (ih _ (hInv _ z y hz)) ((model G).pred_nonneg _ _ _)
  exact fun n z hz => ⟨h n z hz, hi n (h n) z hz⟩

/-- **The accounting, with a price that depends on the memory.** If the rule is priced at every memory it reaches, with `e n z` in
place of a constant, then `n` episodes earn at least `n` episodes of the best behaviour, minus the expected sum of `e` along the
agent's own path, minus `lam` times the room. -/
theorem owed_value (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hL : ∀ a, x a ⬝ᵥ x a ≤ L)
    (hL0 : 0 ≤ L) (hlam : 0 ≤ lam) (hg : ∀ n, Measurable (g n)) (hInv : ∀ n z y, Inv z → Inv ((model G).upd z (g n z) y))
    (hc : ∀ n z, Inv z → best x j0 z - paid x j0 z (g n z) ≤ e n z + lam * Real.log (1 + var x z (g n z) / G.v))
    (hfin : ∀ n z, Inv z →
      Integrable fun y => owed G g e n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y) :
    ∀ n z, Inv z → n * best x j0 z - (owed G g e n z + lam * room G.v L n z.2.1.1)
      ≤ (model G).memory.run (fun y => y j0) 1 g 0 (fun _ => 0) n z := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  have hspec := fun n => Env.run_spec (hw.envelope hr) hr hg (m := 0) (f := fun _ => 0) measurable_const (by simp) n
  simp only [zero_add] at hspec
  intro n
  induction n with
  | zero =>
    intro z _
    have := mul_nonneg hlam (room_nonneg G.v_pos hL0 z.2.1.2 0)
    simp only [Env.run, owed, Nat.cast_zero, zero_mul]; linarith
  | succ n ih =>
    intro z hz
    have d1 := hfin n z hz
    have h1 := hc (n + 1) z hz
    set a := g (n + 1) z with ha
    set l := Real.log (1 + var x z a / G.v) with hl
    set R := room G.v L (n + 1) z.2.1.1 with hR
    have hroom : ∀ y, room G.v L n ((model G).upd z a y).2.1.1 + l ≤ R := fun y => by
      have := room_step (φ := x a) G.v_pos (hL a) z.2.1.2 n
      change room G.v L n (Belief.stepP G.v (G.φ z.1 a) z.2.1.1) + _ ≤ _
      rw [hx]; exact this
    set K : ℝ := lam * (R - l) with hK
    have h := mean_step (j0 := j0) hx z a n K
    have e1 : (model G).memory.run (fun y => y j0) 1 g 0 (fun _ => 0) (n + 1) z =
        (model G).look (fun y => y j0) 1 ((model G).memory.run (fun y => y j0) 1 g 0 (fun _ => 0) n) z a := by
      rw [← DensityModel.look_eq]; simp only [Env.run, zero_add, ← ha]
    have e2 : owed G g e (n + 1) z = e (n + 1) z + ∫ y, owed G g e n ((model G).upd z a y) * (model G).pred z a y := rfl
    rw [e1, e2]
    calc ((n + 1 : ℕ) : ℝ) * best x j0 z
          - (e (n + 1) z + (∫ y, owed G g e n ((model G).upd z a y) * (model G).pred z a y) + lam * R)
        ≤ (∫ y : m → ℝ, (y j0 + (n * best x j0 ((model G).upd z a y) - K)) * (model G).pred z a y)
          - ∫ y, owed G g e n ((model G).upd z a y) * (model G).pred z a y := by
          rw [h.2, hK]; push_cast; linarith
      _ = ∫ y : m → ℝ, ((y j0 + (n * best x j0 ((model G).upd z a y) - K)) * (model G).pred z a y
          - owed G g e n ((model G).upd z a y) * (model G).pred z a y) := (integral_sub h.1 d1).symm
      _ ≤ _ := by
          refine integral_mono (h.1.sub d1) (look_integrable hw (hspec n).1
            (fun z => abs_le_of_env (hw.nonneg n z) ((hspec n).2 z)) z a) fun y => ?_
          have h2 := ih _ (hInv (n + 1) z y hz)
          rw [← ha] at h2
          have h3 := mul_le_mul_of_nonneg_left (hroom y) hlam
          have h4 : y j0 + (n * best x j0 ((model G).upd z a y) - K) - owed G g e n ((model G).upd z a y)
              ≤ y j0 + (model G).memory.run (fun y => y j0) 1 g 0 (fun _ => 0) n ((model G).upd z a y) := by
            rw [hK]; linarith
          have h5 := mul_le_mul_of_nonneg_right h4 ((model G).pred_nonneg z a y)
          simp only [NNReal.coe_one, one_mul]
          linarith

/-- **The loss of a rule with a price that depends on the memory**, against any policy that uses the whole history, the Bayes-adaptive
optimum included: the expected sum of the price along the agent's own path, plus `lam` times the room. -/
theorem owed_loss (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hL : ∀ a, x a ⬝ᵥ x a ≤ L)
    (hL0 : 0 ≤ L) (hlam : 0 ≤ lam) (hg : ∀ n, Measurable (g n)) (hInv : ∀ n z y, Inv z → Inv ((model G).upd z (g n z) y))
    (hc : ∀ n z, Inv z → best x j0 z - paid x j0 z (g n z) ≤ e n z + lam * Real.log (1 + var x z (g n z) / G.v))
    (hfin : ∀ n z, Inv z →
      Integrable fun y => owed G g e n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y)
    {z0 : Mem S k m} (h0 : Inv z0) (N : ℕ) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g hg)
      ≤ owed G g e N z0 + lam * room G.v L N z0.2.1.1 := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  have h1 := (bayes_optimal G hB hB0 zero_le_one hr coord_growth one_pos z0 N).1.2 ⟨π, rfl⟩
  have h2 := V_le_best (j0 := j0) hx hB hB0 N z0
  have h3 := owed_value hx hB hB0 hL hL0 hlam hg hInv hc hfin N z0 h0
  have h4 := Env.ret_play_eq (x0 := z0) (N := N) (hw.envelope hr) one_pos hr (fun _ _ => ENNReal.ofReal_ne_top) hg
  have h5 : (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g hg) = _ :=
    (DensityModel.bayesReturn_eq one_pos hr hw z0 N _).trans h4
  rw [h5]
  linarith

/-- A price `c + η Ψ`, where one write raises `Ψ` on average by at most `C` times the information gained. -/
theorem owed_drift (hL : ∀ a, x a ⬝ᵥ x a ≤ L) (hL0 : 0 ≤ L) (hx : ∀ s a, G.φ s a = x a) (hcc : 0 ≤ c) (hη : 0 ≤ η) (hC : 0 ≤ C)
    (hg : ∀ n, Measurable (g n)) (hΨ : Measurable Ψ) (hΨ0 : ∀ z, 0 ≤ Ψ z) (hInv : ∀ n z y, Inv z → Inv ((model G).upd z (g n z) y))
    (hd : ∀ n z, Inv z → Integrable (fun y => Ψ ((model G).upd z (g n z) y) * (model G).pred z (g n z) y) ∧
      ∫ y, Ψ ((model G).upd z (g n z) y) * (model G).pred z (g n z) y ≤ Ψ z + C * Real.log (1 + var x z (g n z) / G.v)) :
    ∀ n z, Inv z → owed G g (fun _ z => c + η * Ψ z) n z ≤ n * c + n * η * (Ψ z + C * room G.v L n z.2.1.1) ∧
      Integrable fun y =>
        owed G g (fun _ z => c + η * Ψ z) n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y := by
  refine owed_le (fun _ => (hΨ.const_mul η).const_add c) (fun _ z _ => by have := hΨ0 z; positivity) hg hInv
    (fun z _ => by simp) fun n z hz => ?_
  obtain ⟨d1, d2⟩ := hd (n + 1) z hz
  set a := g (n + 1) z
  set l := Real.log (1 + var x z a / G.v)
  set R := room G.v L (n + 1) z.2.1.1 with hR
  set R' := room G.v L n (Belief.stepP G.v (x a) z.2.1.1)
  have hroom : R' + l ≤ R := room_step (φ := x a) G.v_pos (hL a) z.2.1.2 n
  have hR0 : 0 ≤ R := room_nonneg G.v_pos hL0 z.2.1.2 (n + 1)
  have e1 : ∀ y, room G.v L n ((model G).upd z a y).2.1.1 = R' := fun y => by
    change room G.v L n (Belief.stepP G.v (G.φ z.1 a) z.2.1.1) = _; rw [hx]
  have hp := Belief.pred_integral (φ := G.φ z.1 a) G.v_pos z.2.1.2 z.2.2
  have hp1 : Integrable ((model G).pred z a) := hp.1
  have hp2 : ∫ y, (model G).pred z a y = 1 := hp.2
  have e2 : ∀ y, (n * c + n * η * (Ψ ((model G).upd z a y) + C * room G.v L n ((model G).upd z a y).2.1.1)) * (model G).pred z a y
      = (n * c + n * η * (C * R')) * (model G).pred z a y + n * η * (Ψ ((model G).upd z a y) * (model G).pred z a y) := fun y => by
    rw [e1]; ring
  simp only [e2]
  refine ⟨(hp1.const_mul _).add (d1.const_mul _), ?_⟩
  rw [integral_add (hp1.const_mul _) (d1.const_mul _), integral_const_mul, integral_const_mul, hp2]
  have hn : (0 : ℝ) ≤ n * η := by positivity
  have h1 := mul_le_mul_of_nonneg_left (d2.trans (add_le_add_right (mul_le_mul_of_nonneg_left (by linarith : l ≤ R - R') hC) _)) hn
  have h2 : 0 ≤ η * (C * R) := by positivity
  push_cast
  linarith

/-- The loss for such a price. -/
theorem drift_loss (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hL : ∀ a, x a ⬝ᵥ x a ≤ L)
    (hL0 : 0 ≤ L) (hcc : 0 ≤ c) (hlam : 0 ≤ lam) (hη : 0 ≤ η) (hC : 0 ≤ C) (hg : ∀ n, Measurable (g n)) (hΨ : Measurable Ψ)
    (hΨ0 : ∀ z, 0 ≤ Ψ z) (hInv : ∀ n z y, Inv z → Inv ((model G).upd z (g n z) y))
    (hc : ∀ n z, Inv z → best x j0 z - paid x j0 z (g n z) ≤ c + lam * Real.log (1 + var x z (g n z) / G.v) + η * Ψ z)
    (hd : ∀ n z, Inv z → Integrable (fun y => Ψ ((model G).upd z (g n z) y) * (model G).pred z (g n z) y) ∧
      ∫ y, Ψ ((model G).upd z (g n z) y) * (model G).pred z (g n z) y ≤ Ψ z + C * Real.log (1 + var x z (g n z) / G.v))
    {z0 : Mem S k m} (h0 : Inv z0) (N : ℕ) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g hg)
      ≤ N * c + lam * room G.v L N z0.2.1.1 + N * η * (Ψ z0 + C * room G.v L N z0.2.1.1) := by
  have h := owed_drift hL hL0 hx hcc hη hC hg hΨ hΨ0 hInv hd
  have h1 := owed_loss hx hB hB0 hL hL0 hlam hg hInv (fun n z hz => (hc n z hz).trans (le_of_eq (add_right_comm _ _ _))) (fun n z hz => (h n z hz).2) h0 N π
  linarith [(h N z0 h0).1]

end Drift

/-! ### The lossy write -/

section Write

/-- One KDA step on the lossy memory, and then `keep` throws part of the coverage away. -/
noncomputable def write (keep : Matrix k k ℝ → Matrix k k ℝ) (v : ℝ) (φ : k → ℝ) (y : ℝ) (l : Matrix k k ℝ × (k → ℝ)) :
    Matrix k k ℝ × (k → ℝ) :=
  (keep (Belief.stepP v φ l.1), l.2 + (y - φ ⬝ᵥ l.2) • Belief.gain v l.1 φ)

/-- The world of linear outcomes, for an agent whose memory slot holds a lossy pair. -/
noncomputable def lossy (keep : Matrix k k ℝ → Matrix k k ℝ) (hkeep : Measurable keep) (x : A → k → ℝ) (j0 : m) (v : ℝ)
    (hv : 0 < v) : Setup (Matrix k k ℝ × (k → ℝ)) A k m where
  φ _ a := x a
  φ_meas := (measurable_of_countable x).comp measurable_snd
  v := v
  v_pos := hv
  move l a y := write keep v (x a) (y j0) l
  move_meas := by
    have hx : Measurable fun p : ((Matrix k k ℝ × (k → ℝ)) × A) × (m → ℝ) => x p.1.2 :=
      (measurable_of_countable x).comp measurable_fst.snd
    have hP : Measurable fun p : ((Matrix k k ℝ × (k → ℝ)) × A) × (m → ℝ) => p.1.1.1 := measurable_fst.fst.fst
    have hs : Measurable fun p : ((Matrix k k ℝ × (k → ℝ)) × A) × (m → ℝ) => p.1.1.2 := measurable_fst.fst.snd
    have hy : Measurable fun p : ((Matrix k k ℝ × (k → ℝ)) × A) × (m → ℝ) => p.2 j0 := (measurable_pi_apply j0).comp measurable_snd
    refine (hkeep.comp (meas_kda (meas_gain v hP hx) hx measurable_const hP)).prodMk (Measurable.of_eval fun i => ?_)
    exact ((measurable_pi_apply i).comp hs).add ((hy.sub (meas_dot hx hs)).mul (meas_gain v hP hx i))

/-- Pay and variance the lossy memory predicts, and the index the agent maximises. -/
def mean' (x : A → k → ℝ) (l : Matrix k k ℝ × (k → ℝ)) (a : A) : ℝ := x a ⬝ᵥ l.2
def var' (x : A → k → ℝ) (l : Matrix k k ℝ × (k → ℝ)) (a : A) : ℝ := x a ⬝ᵥ l.1 *ᵥ x a
noncomputable def index' (x : A → k → ℝ) (t : ℝ) (l : Matrix k k ℝ × (k → ℝ)) (a : A) : ℝ := mean' x l a + t / 2 * var' x l a

lemma index'_meas (x : A → k → ℝ) (t : ℝ) (a : A) : Measurable fun l : Matrix k k ℝ × (k → ℝ) => index' x t l a :=
  (meas_dot measurable_const measurable_snd).add ((meas_dot measurable_const (meas_mulVec measurable_fst measurable_const)).const_mul _)

/-- A rule that maximises the lossy index exists. Which one is taken at ties never matters below. -/
lemma exists_rule (x : A → k → ℝ) (t : ℝ) : ∃ g : ℕ → Mem (Matrix k k ℝ × (k → ℝ)) k m → A, IsGreedy (fun _ z => index' x t z.1) g :=
  exists_greedy fun _ a => (index'_meas x t a).comp measurable_fst

/-- **No truly lossy write keeps its means within a fixed bound.** One write whose gain, read by a behaviour, differs from the
exact gain puts the two means any distance apart, for some outcome. So `e1` in `lossy_priced` cannot hold on every path. -/
theorem mean_gap_unbounded {v : ℝ} {P P' : Matrix k k ℝ} {φ u s s' : k → ℝ}
    (h : u ⬝ᵥ Belief.gain v P' φ ≠ u ⬝ᵥ Belief.gain v P φ) (C : ℝ) :
    ∃ y : ℝ, C < |u ⬝ᵥ (s' + (y - φ ⬝ᵥ s') • Belief.gain v P' φ) - u ⬝ᵥ (s + (y - φ ⬝ᵥ s) • Belief.gain v P φ)| := by
  set p := u ⬝ᵥ Belief.gain v P' φ
  set q := u ⬝ᵥ Belief.gain v P φ
  have hpq := sub_ne_zero.2 h
  set r := u ⬝ᵥ s' - u ⬝ᵥ s - (φ ⬝ᵥ s') * p + (φ ⬝ᵥ s) * q
  refine ⟨(|C| + 1 - r) / (p - q), ?_⟩
  have e : u ⬝ᵥ (s' + ((|C| + 1 - r) / (p - q) - φ ⬝ᵥ s') • Belief.gain v P' φ)
      - u ⬝ᵥ (s + ((|C| + 1 - r) / (p - q) - φ ⬝ᵥ s) • Belief.gain v P φ) = |C| + 1 := by
    simp only [dotProduct_add, dotProduct_smul, smul_eq_mul]
    change u ⬝ᵥ s' + ((|C| + 1 - r) / (p - q) - φ ⬝ᵥ s') * p - (u ⬝ᵥ s + ((|C| + 1 - r) / (p - q) - φ ⬝ᵥ s) * q) = _
    have : (|C| + 1 - r) / (p - q) * (p - q) = |C| + 1 - r := div_mul_cancel₀ _ hpq
    simp only [r] at this ⊢
    linarith
  rw [e, abs_of_pos (by positivity)]
  linarith [le_abs_self C]

end Write

/-! ### The diagonal write: when its variances keep their ratio to the exact ones -/

section Diagonal

/-- Keep one variance per feature. -/
def diagPart (M : Matrix k k ℝ) : Matrix k k ℝ := diagonal fun i => M i i

lemma diagPart_meas : Measurable (diagPart (k := k)) := meas_matrix fun i j => by
  by_cases h : i = j
  · subst h; simp only [diagPart, diagonal_apply_eq]; exact meas_entry measurable_id i i
  · simpa only [diagPart, diagonal_apply_ne _ h] using measurable_const

lemma form_diag (p φ : k → ℝ) : φ ⬝ᵥ diagonal p *ᵥ φ = ∑ i, p i * φ i ^ 2 := by
  simp only [dotProduct, mulVec_diagonal]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- One diagonal write, in precisions: feature `i` gains `φ i ^ 2` over the noise and the variance of the other features. -/
lemma diag_step {v : ℝ} (hv : 0 < v) {p φ : k → ℝ} (hp : ∀ i, 0 < p i) (i : k) :
    0 < Belief.stepP v φ (diagonal p) i i ∧ (Belief.stepP v φ (diagonal p) i i)⁻¹
      = (p i)⁻¹ + φ i ^ 2 / (v + ∑ j ∈ Finset.univ.erase i, p j * φ j ^ 2) := by
  set r := v + ∑ j ∈ Finset.univ.erase i, p j * φ j ^ 2 with hr
  have hr0 : 0 < r := add_pos_of_pos_of_nonneg hv (Finset.sum_nonneg fun j _ => mul_nonneg (hp j).le (sq_nonneg _))
  have hs : Belief.spread v (diagonal p) φ = r + p i * φ i ^ 2 := by
    rw [Belief.spread, form_diag, ← Finset.sum_erase_add _ _ (Finset.mem_univ i), hr, add_assoc]
  have hs0 : 0 < r + p i * φ i ^ 2 := add_pos_of_pos_of_nonneg hr0 (mul_nonneg (hp i).le (sq_nonneg _))
  have e : Belief.stepP v φ (diagonal p) i i = p i * r / (r + p i * φ i ^ 2) := by
    rw [Belief.stepP, Belief.kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul]
    simp only [Matrix.add_apply, Matrix.sub_apply, vecMulVec_apply, diagonal_apply_eq, vecMul_diagonal, Belief.gain, hs,
      Pi.smul_apply, mulVec_diagonal, smul_eq_mul, Pi.zero_apply, mul_zero, add_zero]
    field_simp; ring
  have hpi := hp i
  rw [e]
  refine ⟨by positivity, ?_⟩
  field_simp

/-- Any trial vector bounds a variance from below. -/
lemma form_ge {P : Matrix k k ℝ} (hP : P.PosDef) (φ y : k → ℝ) : 2 * φ ⬝ᵥ y - y ⬝ᵥ P⁻¹ *ᵥ y ≤ φ ⬝ᵥ P *ᵥ φ := by
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have c : P⁻¹ *ᵥ (P *ᵥ φ) = φ := by rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have h := form_nonneg hP.inv (P *ᵥ φ - y)
  rw [mulVec_sub, c, sub_dotProduct, dotProduct_sub, dotProduct_sub, symm_form hP.inv y (P *ᵥ φ), c, dotProduct_comm (P *ᵥ φ) φ,
    dotProduct_comm y φ] at h
  linarith

section Ratio

open scoped Classical

variable {x : A → k → ℝ} {l0 : k → ℝ} {w : A → ℝ} {P : Matrix k k ℝ} {v b f q : ℝ}

lemma form_precision (l0 : k → ℝ) (w : A → ℝ) (x : A → k → ℝ) (y : k → ℝ) :
    y ⬝ᵥ (diagonal l0 + ∑ a, w a • vecMulVec (x a) (x a)) *ᵥ y = ∑ i, l0 i * y i ^ 2 + ∑ a, w a * (x a ⬝ᵥ y) ^ 2 := by
  rw [add_mulVec, dotProduct_add, form_diag, sum_mulVec, dotProduct_sum]
  congr 1
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, op_smul_eq_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul,
    dotProduct_comm y (x a)]
  ring

/-- Dropping the covariances overstates a variance by at most the number of features a behaviour uses. -/
lemma diag_upper (hP : P.PosDef) (hl : ∀ i, 0 < l0 i) (hw : ∀ a, 0 ≤ w a)
    (hΛ : P⁻¹ = diagonal l0 + ∑ a, w a • vecMulVec (x a) (x a)) (hq : 1 ≤ q)
    (hs : ∀ a, ((Finset.univ.filter fun i => x a i ≠ 0).card : ℝ) ≤ q) (φ : k → ℝ) :
    ∑ i, φ i ^ 2 / (l0 i + ∑ a, w a * x a i ^ 2) ≤ q * φ ⬝ᵥ P *ᵥ φ := by
  set D : k → ℝ := fun i => l0 i + ∑ a, w a * x a i ^ 2 with hD
  have hD0 : ∀ i, 0 < D i := fun i => add_pos_of_pos_of_nonneg (hl i) (Finset.sum_nonneg fun a _ => mul_nonneg (hw a) (sq_nonneg _))
  have hq0 : 0 < q := by linarith
  let y : k → ℝ := fun i => φ i / (D i * q)
  have h := form_ge hP φ y
  rw [hΛ, form_precision] at h
  have h1 : ∀ a, (x a ⬝ᵥ y) ^ 2 ≤ q * ∑ i, x a i ^ 2 * y i ^ 2 := fun a => by
    have e : x a ⬝ᵥ y = ∑ i ∈ Finset.univ.filter fun i => x a i ≠ 0, x a i * y i := by
      rw [dotProduct, Finset.sum_filter_of_ne]
      exact fun i _ h h' => h (by rw [h', zero_mul])
    have h0 := Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul (Finset.univ.filter fun i => x a i ≠ 0) (r := fun i => x a i * y i)
      (f := fun _ => (1 : ℝ)) (g := fun i => (x a i * y i) ^ 2) (fun _ _ => zero_le_one) (fun _ _ => sq_nonneg _)
      fun _ _ => (one_mul _).ge
    rw [Finset.sum_const, nsmul_eq_mul, mul_one] at h0
    rw [e]
    refine h0.trans (mul_le_mul (hs a) ?_ (Finset.sum_nonneg fun _ _ => sq_nonneg _) hq0.le)
    simp only [mul_pow]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun i _ _ => by positivity
  have h2 : ∑ i, l0 i * y i ^ 2 + ∑ a, w a * (x a ⬝ᵥ y) ^ 2 ≤ q * ∑ i, D i * y i ^ 2 := by
    have e : ∑ i, D i * y i ^ 2 = ∑ i, l0 i * y i ^ 2 + ∑ a, w a * ∑ i, x a i ^ 2 * y i ^ 2 := by
      simp only [hD, add_mul, Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum]
      congr 1
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    have h3 : ∑ a, w a * (x a ⬝ᵥ y) ^ 2 ≤ q * ∑ a, w a * ∑ i, x a i ^ 2 * y i ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun a _ => by nlinarith [mul_le_mul_of_nonneg_left (h1 a) (hw a)]
    have h4 : 0 ≤ ∑ i, l0 i * y i ^ 2 := Finset.sum_nonneg fun i _ => mul_nonneg (hl i).le (sq_nonneg _)
    rw [e]; nlinarith
  have e1 : φ ⬝ᵥ y = (∑ i, φ i ^ 2 / D i) / q := by
    rw [dotProduct, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    have := (hD0 i).ne'
    simp only [y]; field_simp
  have e2 : q * ∑ i, D i * y i ^ 2 = (∑ i, φ i ^ 2 / D i) / q := by
    rw [Finset.mul_sum, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    have := (hD0 i).ne'
    simp only [y]; field_simp
  rw [e2] at h2
  rw [e1] at h
  rw [mul_comm, ← div_le_iff₀ hq0]
  linarith

/-- The other writes can only lower a variance below what the behaviour's own `W` units of data leave. -/
lemma own_data_upper (hP : P.PosDef) (hl : ∀ i, 0 < l0 i) (hw : ∀ a, 0 ≤ w a)
    (hΛ : P⁻¹ = diagonal l0 + ∑ a, w a • vecMulVec (x a) (x a)) (a : A) :
    (x a ⬝ᵥ P *ᵥ x a) * (1 + w a * ∑ i, x a i ^ 2 / l0 i) ≤ ∑ i, x a i ^ 2 / l0 i := by
  set s0 := ∑ i, x a i ^ 2 / l0 i with hs0
  set σ := x a ⬝ᵥ P *ᵥ x a with hσ
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have h0 : 0 ≤ s0 := Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hl i).le
  have hσ0 : 0 ≤ σ := form_nonneg hP _
  set y := P *ᵥ x a with hy
  have c : P⁻¹ *ᵥ y = x a := by rw [hy, mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have h1 : y ⬝ᵥ P⁻¹ *ᵥ y = σ := by rw [c, dotProduct_comm]
  rw [hΛ, form_precision] at h1
  have h2 : w a * σ ^ 2 ≤ ∑ a', w a' * (x a' ⬝ᵥ y) ^ 2 :=
    Finset.single_le_sum (f := fun a' => w a' * (x a' ⬝ᵥ y) ^ 2) (fun a' _ => mul_nonneg (hw a') (sq_nonneg _)) (Finset.mem_univ a)
  have h3 : σ ^ 2 ≤ s0 * ∑ i, l0 i * y i ^ 2 := by
    refine Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun i _ => div_nonneg (sq_nonneg _) (hl i).le)
      (fun i _ => mul_nonneg (hl i).le (sq_nonneg _)) fun i _ => le_of_eq ?_
    have := (hl i).ne'
    field_simp
    rfl
  have h4 : σ ^ 2 ≤ s0 * (σ - w a * σ ^ 2) := h3.trans (mul_le_mul_of_nonneg_left (by linarith) h0)
  rcases hσ0.eq_or_lt with h | h
  · rw [← h, zero_mul]; exact h0
  · have : σ * (σ * (1 + w a * s0)) ≤ σ * s0 := by nlinarith
    exact le_of_mul_le_mul_left this h

/-- What stays true of a memory written by diagonal KDA steps beside the exact belief, whatever is played and seen. -/
def Tracked (x : A → k → ℝ) (l0 : k → ℝ) (v b : ℝ) (z : Mem (Matrix k k ℝ × (k → ℝ)) k m) : Prop :=
  ∃ (p : k → ℝ) (w : A → ℝ), z.1.1 = diagonal p ∧ (∀ i, 0 < p i ∧ p i ≤ (l0 i)⁻¹) ∧ (∀ a, 0 ≤ w a) ∧
    z.2.1.1⁻¹ = diagonal l0 + ∑ a, w a • vecMulVec (x a) (x a) ∧
    ∀ i, (p i)⁻¹ ≤ l0 i + ∑ a, w a * x a i ^ 2 ∧ v / (v + b) * (l0 i + ∑ a, w a * x a i ^ 2) ≤ (p i)⁻¹

/-- The share of behaviour `a`'s prior variance that lies on features no other behaviour uses is at least `f`. -/
def Private (x : A → k → ℝ) (l0 : k → ℝ) (f : ℝ) (a : A) : Prop :=
  f * ∑ i, x a i ^ 2 / l0 i ≤ ∑ i ∈ Finset.univ.filter (fun i => ∀ b, b ≠ a → x b i = 0), x a i ^ 2 / l0 i

/-- **When the diagonal write keeps its variances honest.** Every behaviour uses at most `q` features, and a share `f` of its prior
variance lies on features of its own. Then the diagonal variance is between `f` times and `q (1 + b / v)` times the exact one,
after any history. `b` bounds the prior variances. -/
theorem diag_ratio (hv : 0 < v) (hl : ∀ i, 0 < l0 i) (hb : 0 ≤ b) (hq : 1 ≤ q)
    (hs : ∀ a, ((Finset.univ.filter fun i => x a i ≠ 0).card : ℝ) ≤ q) {z : Mem (Matrix k k ℝ × (k → ℝ)) k m}
    (hz : Tracked x l0 v b z) (a : A) :
    (0 ≤ f → Private x l0 f a → f * var x z a ≤ var' x z.1 a) ∧ var' x z.1 a ≤ q * (1 + b / v) * var x z a := by
  obtain ⟨p, w, hp, hp0, hw, hΛ, hpw⟩ := hz
  have hP := z.2.1.2
  have e : var' x z.1 a = ∑ i, p i * x a i ^ 2 := by rw [var', hp, form_diag]
  have hD0 : ∀ i, 0 < l0 i + ∑ a, w a * x a i ^ 2 := fun i =>
    add_pos_of_pos_of_nonneg (hl i) (Finset.sum_nonneg fun a _ => mul_nonneg (hw a) (sq_nonneg _))
  constructor
  · intro hf0 hf
    set s0 := ∑ i, x a i ^ 2 / l0 i with hs0
    have h0 : ∀ i, 0 ≤ x a i ^ 2 / l0 i := fun i => div_nonneg (sq_nonneg _) (hl i).le
    have hs00 : 0 ≤ s0 := Finset.sum_nonneg fun i _ => h0 i
    have hT : 0 < 1 + w a * s0 := by have := hw a; positivity
    have h1 := own_data_upper hP hl hw hΛ a
    rw [← hs0, ← le_div_iff₀ hT] at h1
    have h2 : (∑ i ∈ Finset.univ.filter (fun i => ∀ b, b ≠ a → x b i = 0), x a i ^ 2 / l0 i) / (1 + w a * s0)
        ≤ ∑ i, p i * x a i ^ 2 := by
      rw [Finset.sum_div]
      refine (Finset.sum_le_sum fun i hi => ?_).trans
        (Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun i _ _ => mul_nonneg (hp0 i).1.le (sq_nonneg _))
      have hi' := (Finset.mem_filter.1 hi).2
      have e1 : ∑ b, w b * x b i ^ 2 = w a * x a i ^ 2 :=
        Finset.sum_eq_single a (fun b _ hba => by rw [hi' b hba]; ring) fun h => absurd (Finset.mem_univ a) h
      have h3 := (hpw i).1
      rw [e1] at h3
      have h4 : (l0 i + w a * x a i ^ 2)⁻¹ ≤ p i := inv_le_of_inv_le₀ (hp0 i).1 h3
      have hl' := hl i
      have hwa := hw a
      have h5 : x a i ^ 2 / l0 i / (1 + w a * s0) ≤ (l0 i + w a * x a i ^ 2)⁻¹ * x a i ^ 2 := by
        have : l0 i + w a * x a i ^ 2 = l0 i * (1 + w a * (x a i ^ 2 / l0 i)) := by field_simp
        rw [this, mul_inv, mul_right_comm, ← div_eq_inv_mul, div_eq_mul_inv (x a i ^ 2 / l0 i)]
        refine mul_le_mul_of_nonneg_left (inv_anti₀ (by have := h0 i; positivity) ?_) (h0 i)
        gcongr
        exact Finset.single_le_sum (f := fun i => x a i ^ 2 / l0 i) (fun i _ => h0 i) (Finset.mem_univ i)
      exact h5.trans (mul_le_mul_of_nonneg_right h4 (sq_nonneg _))
    rw [e]
    refine le_trans ?_ h2
    calc f * var x z a ≤ f * (s0 / (1 + w a * s0)) := mul_le_mul_of_nonneg_left h1 hf0
      _ = f * s0 / (1 + w a * s0) := (mul_div_assoc _ _ _).symm
      _ ≤ _ := div_le_div_of_nonneg_right hf hT.le
  · have h := diag_upper hP hl hw hΛ hq hs (x a)
    rw [e]
    calc ∑ i, p i * x a i ^ 2 ≤ ∑ i, (1 + b / v) * (x a i ^ 2 / (l0 i + ∑ a, w a * x a i ^ 2)) := by
          refine Finset.sum_le_sum fun i _ => ?_
          have hθ : 0 < v / (v + b) := by positivity
          have h1 := inv_anti₀ (mul_pos hθ (hD0 i)) (hpw i).2
          rw [inv_inv, mul_inv, inv_div] at h1
          have h2 := mul_le_mul_of_nonneg_right h1 (sq_nonneg (x a i))
          refine h2.trans_eq ?_
          field_simp
      _ = (1 + b / v) * ∑ i, x a i ^ 2 / (l0 i + ∑ a, w a * x a i ^ 2) := (Finset.mul_sum _ _ _).symm
      _ ≤ (1 + b / v) * (q * var x z a) := mul_le_mul_of_nonneg_left h (by positivity)
      _ = _ := by ring

/-- `Tracked` holds at birth, if the prior has independent features, and survives every write. -/
lemma tracked_start (hv : 0 < v) (hl : ∀ i, 0 < l0 i) (hb : 0 ≤ b) {z : Mem (Matrix k k ℝ × (k → ℝ)) k m}
    (h1 : z.2.1.1 = diagonal fun i => (l0 i)⁻¹) (h2 : z.1.1 = z.2.1.1) : Tracked x l0 v b z := by
  refine ⟨fun i => (l0 i)⁻¹, 0, h2.trans h1, fun i => ⟨inv_pos.2 (hl i), le_rfl⟩, fun _ => le_rfl, ?_, fun i => ?_⟩
  · rw [h1]
    simp only [Pi.zero_apply, zero_smul, Finset.sum_const_zero, add_zero]
    refine Matrix.inv_eq_left_inv ?_
    rw [diagonal_mul_diagonal, ← diagonal_one]
    exact congrArg diagonal (funext fun i => mul_inv_cancel₀ (hl i).ne')
  · simp only [Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero, inv_inv]
    exact ⟨le_rfl, mul_le_of_le_one_left (hl i).le ((div_le_one (by positivity)).2 (by linarith))⟩

lemma tracked_step {j0 : m} (hv : 0 < v) (hl : ∀ i, 0 < l0 i) (hb : ∀ a, ∑ i, x a i ^ 2 / l0 i ≤ b)
    {z : Mem (Matrix k k ℝ × (k → ℝ)) k m} (hz : Tracked x l0 v b z) (a : A) (y : m → ℝ) :
    Tracked x l0 v b ((model (lossy diagPart diagPart_meas x j0 v hv)).upd z a y) := by
  obtain ⟨p, w, hp, hp0, hw, hΛ, hpw⟩ := hz
  have hp' := diag_step (φ := x a) hv fun i => (hp0 i).1
  have hsum : ∀ F : A → ℝ, ∑ c, (w c + if c = a then v⁻¹ else 0) * F c = ∑ c, w c * F c + v⁻¹ * F a := fun F => by
    simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  have hb0 : 0 ≤ b := (Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hl i).le).trans (hb a)
  refine ⟨fun i => Belief.stepP v (x a) (diagonal p) i i, fun c => w c + if c = a then v⁻¹ else 0, ?_, fun i => ⟨(hp' i).1, ?_⟩,
    fun c => ?_, ?_, fun i => ?_⟩
  · change diagPart (Belief.stepP v (x a) z.1.1) = _
    rw [hp]; rfl
  · refine le_trans ?_ (hp0 i).2
    rw [← inv_le_inv₀ (hp0 i).1 (hp' i).1, (hp' i).2]
    exact le_add_of_nonneg_right (div_nonneg (sq_nonneg _)
      (add_nonneg hv.le (Finset.sum_nonneg fun j _ => mul_nonneg (hp0 j).1.le (sq_nonneg _))))
  · have := hw c; have := inv_pos.2 hv; dsimp only; split_ifs <;> linarith
  · change (Belief.stepP v (x a) z.2.1.1)⁻¹ = _
    rw [Belief.stepP_inv hv z.2.1.2, hΛ, add_assoc]
    congr 1
    simp only [add_smul, Finset.sum_add_distrib, ite_smul, zero_smul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  · set r := v + ∑ j ∈ Finset.univ.erase i, p j * x a j ^ 2 with hr
    have hr1 : v ≤ r := le_add_of_nonneg_right (Finset.sum_nonneg fun j _ => mul_nonneg (hp0 j).1.le (sq_nonneg _))
    have hr2 : r ≤ v + b := by
      refine add_le_add_right (le_trans ?_ (hb a)) v
      refine (Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset i _) fun j _ _ =>
        mul_nonneg (hp0 j).1.le (sq_nonneg _)).trans (Finset.sum_le_sum fun j _ => ?_)
      rw [div_eq_inv_mul]; exact mul_le_mul_of_nonneg_right (hp0 j).2 (sq_nonneg _)
    have h0 := sq_nonneg (x a i)
    simp only [hsum fun c => x c i ^ 2]
    rw [(hp' i).2, ← hr]
    constructor
    · have : x a i ^ 2 / r ≤ v⁻¹ * x a i ^ 2 := by
        rw [← div_eq_inv_mul]; exact div_le_div_of_nonneg_left h0 hv hr1
      linarith [(hpw i).1]
    · have : v / (v + b) * (v⁻¹ * x a i ^ 2) ≤ x a i ^ 2 / r := by
        have e : v / (v + b) * (v⁻¹ * x a i ^ 2) = x a i ^ 2 / (v + b) := by field_simp
        rw [e]; exact div_le_div_of_nonneg_left h0 (by linarith) hr2
      linarith [(hpw i).2, mul_add (v / (v + b)) (l0 i + ∑ c, w c * x c i ^ 2) (v⁻¹ * x a i ^ 2)]

/-- So the diagonal agent is priced wherever its means are within `e1`, if every behaviour has a private share `f > 0`. -/
theorem diagonal_priced {j0 : m} {t e1 : ℝ} {g : A} (hv : 0 < v) (hl : ∀ i, 0 < l0 i) (hb : 0 ≤ b) (hq : 1 ≤ q)
    (hs : ∀ a, ((Finset.univ.filter fun i => x a i ≠ 0).card : ℝ) ≤ q) (hf : 0 < f) (hpriv : ∀ a, Private x l0 f a) (ht : 0 < t)
    {z : Mem (Matrix k k ℝ × (k → ℝ)) k m} (hz : Tracked x l0 v b z) (hm : ∀ a, |mean' x z.1 a - paid x j0 z a| ≤ e1)
    (hvar : var x z g ≤ b) (hg : ∀ a, index' x t z.1 a ≤ index' x t z.1 g) :
    best x j0 z - paid x j0 z g ≤ (2 * e1 + (Real.log (Fintype.card A) + 1) / (f * t))
      + q * (1 + b / v) * (t / 2) * (v + b) * Real.log (1 + var x z g / v) := by
  have h := lossy_priced (e2 := 0) (e3 := 0) ht hf (by positivity : 0 ≤ q * (1 + b / v)) hv hm
    (fun a => by rw [add_zero]; exact (diag_ratio hv hl hb hq hs hz a).1 hf.le (hpriv a))
    (by rw [add_zero]; exact (diag_ratio (f := f) hv hl hb hq hs hz g).2) hvar hg
  simpa only [add_zero, mul_zero] using h

end Ratio

/-! ### Behaviours with features of their own: the diagonal write loses little, though it is not the Bayes write -/

section Disjoint

lemma normal_var (c : ℝ) {s : ℝ} (hs : 0 < s) :
    Integrable (fun y => (y - c) ^ 2 * Belief.normal c s y) ∧ ∫ y, (y - c) ^ 2 * Belief.normal c s y = s := by
  have hV0 : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  have e : ∀ y, (y - c) ^ 2 * Belief.normal c s y = gaussianPDFReal c s.toNNReal y • (y - c) ^ 2 := fun y => by
    rw [normal_eq c hs, smul_eq_mul, mul_comm]
  have hL : MemLp (fun y => y - c) 2 (gaussianReal c s.toNNReal) := (memLp_id_gaussianReal 2).sub (memLp_const c)
  have i := hL.integrable_sq
  simp only [e]
  constructor
  · rw [gaussianReal_of_var_ne_zero _ hV0, integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF c _)
        (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at i
    simpa only [toReal_gaussianPDF] using i
  · rw [← integral_gaussianReal_eq_integral_smul hV0]
    have h := variance_id_gaussianReal (μ := c) (v := s.toNNReal)
    rw [variance_eq_integral measurable_id.aemeasurable] at h
    simpa only [id, integral_id_gaussianReal, Real.coe_toNNReal s hs.le] using h

lemma pred_var {v : ℝ} {φ : k → ℝ} (hv : 0 < v) {P : Matrix k k ℝ} (hP : P.PosDef) (S : Matrix k m ℝ) (j : m) :
    Integrable (fun y : m → ℝ => (y j - φ ⬝ᵥ fun i => S i j) ^ 2 * Belief.pred v φ P S y) ∧
      ∫ y : m → ℝ, (y j - φ ⬝ᵥ fun i => S i j) ^ 2 * Belief.pred v φ P S y = Belief.spread v P φ := by
  have hs := Belief.spread_pos (φ := φ) hv hP
  let f : m → ℝ → ℝ := fun l t => (if l = j then (t - φ ⬝ᵥ fun i => S i j) ^ 2 else 1)
    * Belief.normal (φ ⬝ᵥ fun i => S i l) (Belief.spread v P φ) t
  have e : ∀ y : m → ℝ, (y j - φ ⬝ᵥ fun i => S i j) ^ 2 * Belief.pred v φ P S y = ∏ l, f l (y l) := fun y => by
    simp only [f, Finset.prod_mul_distrib, Finset.prod_ite_eq', Finset.mem_univ, ite_true]; rfl
  have hf : ∀ l, Integrable (f l) := fun l => by
    by_cases h : l = j
    · subst h; simpa [f] using (normal_var _ hs).1
    · simpa [f, h] using (Belief.normal_integral _ hs).1
  simp only [e]
  refine ⟨Integrable.fintype_prod hf, ?_⟩
  rw [integral_fintype_prod_volume_eq_prod, Finset.prod_eq_single j]
  · simpa [f] using (normal_var (φ ⬝ᵥ fun i => S i j) hs).2
  · intro l _ h; simpa [f, h] using (Belief.normal_integral (φ ⬝ᵥ fun i => S i l) hs).2
  · simp

/-- Mean of a quadratic in the surprise. -/
lemma pred_quadratic {v : ℝ} {φ : k → ℝ} (hv : 0 < v) {P : Matrix k k ℝ} (hP : P.PosDef) (S : Matrix k m ℝ) (j : m) (a0 a1 a2 : ℝ) :
    Integrable (fun y : m → ℝ => (a0 + a1 * (y j - φ ⬝ᵥ fun i => S i j) + a2 * (y j - φ ⬝ᵥ fun i => S i j) ^ 2)
      * Belief.pred v φ P S y) ∧
    ∫ y : m → ℝ, (a0 + a1 * (y j - φ ⬝ᵥ fun i => S i j) + a2 * (y j - φ ⬝ᵥ fun i => S i j) ^ 2) * Belief.pred v φ P S y
      = a0 + a2 * Belief.spread v P φ := by
  set c := φ ⬝ᵥ fun i => S i j with hc
  have h0 := Belief.pred_integral (φ := φ) hv hP S
  have h1 := pred_mean (φ := φ) hv hP S j
  have h2 := pred_var (φ := φ) hv hP S j
  rw [← hc] at h1 h2
  have e : ∀ y : m → ℝ, (a0 + a1 * (y j - c) + a2 * (y j - c) ^ 2) * Belief.pred v φ P S y = (a0 - a1 * c) * Belief.pred v φ P S y
      + (a1 * (y j * Belief.pred v φ P S y) + a2 * ((y j - c) ^ 2 * Belief.pred v φ P S y)) := fun y => by ring
  have i12 := (h1.1.const_mul a1).add (h2.1.const_mul a2)
  simp only [e]
  refine ⟨(h0.1.const_mul _).add i12, ?_⟩
  have e1 := integral_add (h0.1.const_mul (a0 - a1 * c)) i12
  have e2 := integral_add (h1.1.const_mul a1) (h2.1.const_mul a2)
  simp only [Pi.add_apply] at e1 e2
  rw [e1, e2, integral_const_mul, integral_const_mul, integral_const_mul, h0.2, h1.2, h2.2]
  ring

lemma step_form (v : ℝ) (P : Matrix k k ℝ) (φ u w : k → ℝ) :
    u ⬝ᵥ Belief.stepP v φ P *ᵥ w = u ⬝ᵥ P *ᵥ w - (u ⬝ᵥ P *ᵥ φ) * (φ ⬝ᵥ P *ᵥ w) / Belief.spread v P φ := by
  have h : Belief.stepP v φ P = P - vecMulVec (Belief.gain v P φ) (φ ᵥ* P) := by
    rw [Belief.stepP, Belief.kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul]; ext; simp [vecMulVec_apply]
  rw [h, Matrix.sub_mulVec, dotProduct_sub, vecMulVec_mulVec, op_smul_eq_smul, dotProduct_smul, Belief.gain, dotProduct_smul,
    ← dotProduct_mulVec, smul_eq_mul, smul_eq_mul, div_eq_mul_inv]
  ring

lemma dot_gain (v : ℝ) (P : Matrix k k ℝ) (φ u : k → ℝ) :
    u ⬝ᵥ Belief.gain v P φ = u ⬝ᵥ P *ᵥ φ / Belief.spread v P φ := by
  rw [Belief.gain, dotProduct_smul, smul_eq_mul, div_eq_inv_mul]

/-- How far the lossy mean of a behaviour is from the exact one, and the total over behaviours in units of posterior variance. -/
def gap (x : A → k → ℝ) (j0 : m) (z : Mem (Matrix k k ℝ × (k → ℝ)) k m) (a : A) : ℝ := mean' x z.1 a - paid x j0 z a
noncomputable def blur (x : A → k → ℝ) (j0 : m) (z : Mem (Matrix k k ℝ × (k → ℝ)) k m) : ℝ := ∑ a, gap x j0 z a ^ 2 / var x z a

lemma gap_meas (x : A → k → ℝ) (j0 : m) (a : A) : Measurable fun z : Mem (Matrix k k ℝ × (k → ℝ)) k m => gap x j0 z a :=
  (meas_dot measurable_const measurable_fst.snd).sub
    (meas_dot measurable_const (Measurable.of_eval fun i => meas_entry measurable_snd.snd i j0))

lemma var_meas (x : A → k → ℝ) (a : A) : Measurable fun z : Mem S k m => var x z a :=
  meas_dot measurable_const (meas_mulVec (measurable_subtypeVal.comp measurable_snd.fst) measurable_const)

lemma blur_meas (x : A → k → ℝ) (j0 : m) : Measurable (blur x j0) :=
  Finset.measurable_sum _ fun a _ => ((gap_meas x j0 a).pow_const 2).div (var_meas x a)

lemma blur_arith {v s s' β D : ℝ} (hv : 0 < v) (hs : 0 < s) (h1 : s ≤ s') (h2 : s' ≤ β * s) :
    (D * (1 - s' / (v + s'))) ^ 2 / (s - s * s / (v + s)) + (s' / (v + s') - s / (v + s)) ^ 2 / (s - s * s / (v + s)) * (v + s)
      ≤ D ^ 2 / s + (β - 1) ^ 2 * Real.log (1 + s / v) := by
  have hs' : 0 < s' := by linarith
  have e0 : s - s * s / (v + s) = s * v / (v + s) := by field_simp; ring
  have p1 : (D * (1 - s' / (v + s'))) ^ 2 / (s - s * s / (v + s)) ≤ D ^ 2 / s := by
    have e : (D * (1 - s' / (v + s'))) ^ 2 / (s - s * s / (v + s)) = D ^ 2 / s * (v * (v + s) / (v + s') ^ 2) := by
      rw [e0]; field_simp; ring
    rw [e]
    refine mul_le_of_le_one_right (by positivity) ((div_le_one (by positivity)).2 ?_)
    nlinarith
  have hlog : s / (v + s) ≤ Real.log (1 + s / v) := by
    have h := Real.one_sub_inv_le_log_of_pos (by positivity : 0 < 1 + s / v)
    have e : 1 - (1 + s / v)⁻¹ = s / (v + s) := by field_simp; ring
    rwa [e] at h
  have p2 : (s' / (v + s') - s / (v + s)) ^ 2 / (s - s * s / (v + s)) * (v + s) ≤ (β - 1) ^ 2 * (s / (v + s)) := by
    have e : (s' / (v + s') - s / (v + s)) ^ 2 / (s - s * s / (v + s)) * (v + s) = v * (s' - s) ^ 2 / (s * (v + s') ^ 2) := by
      rw [e0]; field_simp; ring
    have e' : (β - 1) ^ 2 * (s / (v + s)) = (β - 1) ^ 2 * s / (v + s) := by ring
    rw [e, e', div_le_div_iff₀ (by positivity) (by positivity)]
    have h3 : (s' - s) ^ 2 ≤ ((β - 1) * s) ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
    have h4 : v * (v + s) ≤ (v + s') ^ 2 := by nlinarith
    calc v * (s' - s) ^ 2 * (v + s) = (s' - s) ^ 2 * (v * (v + s)) := by ring
      _ ≤ ((β - 1) * s) ^ 2 * (v + s') ^ 2 := mul_le_mul h3 h4 (by positivity) (sq_nonneg _)
      _ = _ := by ring
  linarith [mul_le_mul_of_nonneg_left hlog (sq_nonneg (β - 1))]

variable {x : A → k → ℝ} {l0 : k → ℝ} {v b q t : ℝ} {j0 : m}

/-- Exact covariances between behaviours that share no feature stay zero. -/
def Apart (x : A → k → ℝ) (z : Mem (Matrix k k ℝ × (k → ℝ)) k m) : Prop := ∀ a c, a ≠ c → x a ⬝ᵥ z.2.1.1 *ᵥ x c = 0

lemma apart_step (hv : 0 < v) {z : Mem (Matrix k k ℝ × (k → ℝ)) k m} (hz : Apart x z) (a : A) (y : m → ℝ) :
    Apart x ((model (lossy diagPart diagPart_meas x j0 v hv)).upd z a y) := by
  intro c d hcd
  change x c ⬝ᵥ Belief.stepP v (x a) z.2.1.1 *ᵥ x d = 0
  rw [step_form, hz c d hcd]
  by_cases h : c = a
  · rw [hz a d (h ▸ hcd)]; simp
  · rw [hz c a h]; simp

/-- **One write raises the blur of the means, on average, by at most `(β - 1)²` times the information gained.** `β` bounds how much
the lossy variance overstates the exact one. -/
theorem blur_drift (hv : 0 < v) (hdis : ∀ a c, a ≠ c → ∀ i, x a i * x c i = 0) {β : ℝ} {z : Mem (Matrix k k ℝ × (k → ℝ)) k m}
    (hdiag : ∃ p, z.1.1 = diagonal p) (hz : Apart x z) (hpos : ∀ a, 0 < var x z a) (a : A) (h1 : var x z a ≤ var' x z.1 a)
    (h2 : var' x z.1 a ≤ β * var x z a) :
    let D := model (lossy diagPart diagPart_meas x j0 v hv)
    Integrable (fun y => blur x j0 (D.upd z a y) * D.pred z a y) ∧
      ∫ y, blur x j0 (D.upd z a y) * D.pred z a y ≤ blur x j0 z + (β - 1) ^ 2 * Real.log (1 + var x z a / v) := by
  classical
  intro D
  obtain ⟨p, hp⟩ := hdiag
  set c := x a ⬝ᵥ fun i => z.2.2 i j0 with hc
  set s := var x z a with hs
  set s' := var' x z.1 a with hs'
  have hs0 : 0 < s := hpos a
  have e1 : Belief.spread v z.2.1.1 (x a) = v + s := rfl
  have e2 : Belief.spread v z.1.1 (x a) = v + s' := rfl
  have hgap : ∀ y d, gap x j0 (D.upd z a y) d = gap x j0 z d + (y j0 - c - gap x j0 z a) * (x d ⬝ᵥ z.1.1 *ᵥ x a / (v + s'))
      - (y j0 - c) * (x d ⬝ᵥ z.2.1.1 *ᵥ x a / (v + s)) := fun y d => by
    have h3 : mean' x (D.upd z a y).1 d = mean' x z.1 d + (y j0 - x a ⬝ᵥ z.1.2) * (x d ⬝ᵥ z.1.1 *ᵥ x a / (v + s')) := by
      change x d ⬝ᵥ (z.1.2 + (y j0 - x a ⬝ᵥ z.1.2) • Belief.gain v z.1.1 (x a)) = _
      rw [dotProduct_add, dotProduct_smul, dot_gain, e2]; rfl
    have h4 : paid x j0 (D.upd z a y) d = paid x j0 z d + (y j0 - c) * (x d ⬝ᵥ z.2.1.1 *ᵥ x a / (v + s)) := by
      change x d ⬝ᵥ (fun i => Belief.stepS v (x a) y z.2.1.1 z.2.2 i j0) = _
      rw [Belief.stepS_col, dotProduct_add, dotProduct_smul, dot_gain, e1]; rfl
    have h5 : y j0 - x a ⬝ᵥ z.1.2 = y j0 - c - gap x j0 z a := by
      change _ = y j0 - c - (x a ⬝ᵥ z.1.2 - c); ring
    change mean' x (D.upd z a y).1 d - paid x j0 (D.upd z a y) d = _
    rw [h3, h4, h5, show gap x j0 z d = mean' x z.1 d - paid x j0 z d from rfl]; ring
  have hvar : ∀ y d, var x (D.upd z a y) d = var x z d - (x d ⬝ᵥ z.2.1.1 *ᵥ x a) * (x a ⬝ᵥ z.2.1.1 *ᵥ x d) / (v + s) := fun y d =>
    step_form v z.2.1.1 (x a) (x d) (x d)
  have hother : ∀ y d, d ≠ a → gap x j0 (D.upd z a y) d ^ 2 / var x (D.upd z a y) d = gap x j0 z d ^ 2 / var x z d := by
    intro y d hd
    have h3 : x d ⬝ᵥ z.1.1 *ᵥ x a = 0 := by
      rw [hp]; simp only [dotProduct, mulVec_diagonal]
      exact Finset.sum_eq_zero fun i _ => by rw [mul_left_comm, hdis d a hd i, mul_zero]
    rw [hgap, hvar, h3, hz d a hd]; simp
  set g := gap x j0 z a with hg
  set r := ∑ d ∈ Finset.univ.erase a, gap x j0 z d ^ 2 / var x z d with hr
  set sn := s - s * s / (v + s) with hsn
  have hblur : ∀ y, blur x j0 (D.upd z a y) = (r + (g * (1 - s' / (v + s'))) ^ 2 / sn)
      + (2 * (g * (1 - s' / (v + s'))) * (s' / (v + s') - s / (v + s)) / sn) * (y j0 - c)
      + (s' / (v + s') - s / (v + s)) ^ 2 / sn * (y j0 - c) ^ 2 := fun y => by
    rw [blur, ← Finset.sum_erase_add _ _ (Finset.mem_univ a),
      Finset.sum_congr rfl fun d hd => hother y d (Finset.ne_of_mem_erase hd), hgap, hvar]
    change r + (g + (y j0 - c - g) * (s' / (v + s')) - (y j0 - c) * (s / (v + s))) ^ 2 / sn = _
    ring
  have hz' : blur x j0 z = r + g ^ 2 / s := by rw [blur, ← Finset.sum_erase_add _ _ (Finset.mem_univ a)]
  have h := pred_quadratic (φ := x a) hv z.2.1.2 z.2.2 j0 (r + (g * (1 - s' / (v + s'))) ^ 2 / sn)
    (2 * (g * (1 - s' / (v + s'))) * (s' / (v + s') - s / (v + s)) / sn) ((s' / (v + s') - s / (v + s)) ^ 2 / sn)
  simp only [hblur]
  refine ⟨h.1, h.2.trans_le ?_⟩
  rw [hz', e1]
  linarith [blur_arith (D := g) hv hs0 h1 h2]

/-- **The diagonal write is enough when no two behaviours share a feature**, although it is not the Bayes write unless each uses
only one. Behaviours use at most `q` features, prior variances are at most `b`, `β = q (1 + b / v)`. For every bonus weight `t`
the loss against any policy is at most `2 N (log |A| + 1 + (β - 1)² R) / t + (β + 1/2) t (v + b) R / 2`, with `R` the room, of order
`d log N`. With `t` of order `√N` this is `√N log N`. -/
theorem diagonal_loss (hv : 0 < v) (hl : ∀ i, 0 < l0 i) (hb : ∀ a, ∑ i, x a i ^ 2 / l0 i ≤ b) (hq : 1 ≤ q)
    (hs : ∀ a, ((Finset.univ.filter fun i => x a i ≠ 0).card : ℝ) ≤ q) (hdis : ∀ a c, a ≠ c → ∀ i, x a i * x c i = 0)
    (hne : ∀ a, x a ≠ 0) {L : ℝ} (hL : ∀ a, x a ⬝ᵥ x a ≤ L) (ht : 0 < t) {z0 : Mem (Matrix k k ℝ × (k → ℝ)) k m}
    (hP0 : z0.2.1.1 = diagonal fun i => (l0 i)⁻¹) (h0 : z0.1 = (z0.2.1.1, fun i => z0.2.2 i j0))
    {g : ℕ → Mem (Matrix k k ℝ × (k → ℝ)) k m → A} (hg : IsGreedy (fun _ z => index' x t z.1) g) (N : ℕ) (π : Policy A (m → ℝ)) :
    let D := model (lossy diagPart diagPart_meas x j0 v hv)
    let β := q * (1 + b / v)
    let R := room v L N z0.2.1.1
    D.bayesReturn (fun y => y j0) 1 z0 N π - D.bayesReturn (fun y => y j0) 1 z0 N (D.play z0 N g hg.meas)
      ≤ N * (2 * (Real.log (Fintype.card A) + 1) / t) + (β + 1 / 2) * (t / 2) * (v + b) * R + N * (2 / t) * ((β - 1) ^ 2 * R) := by
  classical
  intro D β R
  have a0 := Classical.arbitrary A
  have hb0 : 0 ≤ b := (Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hl i).le).trans (hb a0)
  have hβ : 1 ≤ β := by
    have : 0 ≤ b / v := by positivity
    simp only [β]; nlinarith
  have hL0 : 0 ≤ L := (by simpa using dotProduct_star_self_nonneg (x a0) : 0 ≤ x a0 ⬝ᵥ x a0).trans (hL a0)
  have hB : ∀ (l : Matrix k k ℝ × (k → ℝ)) (a : A) (i : k), |(lossy diagPart diagPart_meas x j0 v hv).φ l a i| ≤ ∑ a, ∑ i, |x a i| :=
    fun l a i => (Finset.single_le_sum (f := fun i => |x a i|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)).trans
      (Finset.single_le_sum (f := fun a => ∑ i, |x a i|) (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (Finset.mem_univ a))
  have hpos : ∀ (z : Mem (Matrix k k ℝ × (k → ℝ)) k m) a, 0 < var x z a := fun z a => by
    have := z.2.1.2.dotProduct_mulVec_pos (hne a)
    rw [star_trivial] at this; exact this
  have hpriv : ∀ a, Private x l0 1 a := fun a => by
    rw [Private, one_mul]
    refine (Finset.sum_subset (Finset.filter_subset _ _) fun i _ hi => ?_).ge
    have : ¬ ∀ c, c ≠ a → x c i = 0 := fun h => hi (Finset.mem_filter.2 ⟨Finset.mem_univ _, h⟩)
    push Not at this
    obtain ⟨c, hca, hci⟩ := this
    have := (mul_eq_zero.1 (hdis a c hca.symm i)).resolve_right hci
    rw [this]; simp
  let Inv : Mem (Matrix k k ℝ × (k → ℝ)) k m → Prop := fun z => Tracked x l0 v b z ∧ Apart x z ∧ ∀ a, var x z a ≤ b
  have hlo : ∀ z, Inv z → ∀ a, var x z a ≤ var' x z.1 a := fun z hz a => by
    simpa only [one_mul] using (diag_ratio (f := 1) hv hl hb0 hq hs hz.1 a).1 zero_le_one (hpriv a)
  have hhi : ∀ z, Inv z → ∀ a, var' x z.1 a ≤ β * var x z a := fun z hz a => (diag_ratio (f := 1) hv hl hb0 hq hs hz.1 a).2
  have start : Inv z0 := by
    refine ⟨tracked_start hv hl hb0 hP0 (by rw [h0]), fun a c hac => ?_, fun a => ?_⟩
    · rw [hP0]; simp only [dotProduct, mulVec_diagonal]
      exact Finset.sum_eq_zero fun i _ => by rw [mul_left_comm, hdis a c hac i, mul_zero]
    · rw [var, hP0, form_diag]
      refine (le_of_eq (Finset.sum_congr rfl fun i _ => ?_)).trans (hb a)
      rw [div_eq_inv_mul]
  have hsum : blur x j0 z0 = 0 := by
    refine Finset.sum_eq_zero fun a _ => ?_
    have : gap x j0 z0 a = 0 := by rw [gap, mean', paid, h0, sub_self]
    rw [this]; simp
  have hlog : 0 ≤ Real.log (Fintype.card A) := Real.log_natCast_nonneg _
  have h := drift_loss (j0 := j0) (G := lossy diagPart diagPart_meas x j0 v hv) (g := g) (Inv := Inv) (Ψ := blur x j0)
    (c := 2 * (Real.log (Fintype.card A) + 1) / t) (lam := (β + 1 / 2) * (t / 2) * (v + b)) (η := 2 / t) (C := (β - 1) ^ 2)
    (fun _ _ => rfl) hB (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) hL hL0 (by positivity) (by positivity)
    (by positivity) (sq_nonneg _) hg.meas (blur_meas x j0) (fun z => Finset.sum_nonneg fun a _ => div_nonneg (sq_nonneg _) (hpos z a).le)
    (fun n z y hz => ⟨tracked_step hv hl hb hz.1 _ y, apart_step hv hz.2.1 _ y, fun a =>
      (step_form_le hv z.2.1.2 (x a)).trans (hz.2.2 a)⟩)
    (fun n z hz => by
      have hm : ∀ a, (mean' x z.1 a - paid x j0 z a) ^ 2 ≤ blur x j0 z * var x z a := fun a => by
        rw [← div_le_iff₀ (hpos z a)]
        exact Finset.single_le_sum (f := fun a => gap x j0 z a ^ 2 / var x z a)
          (fun a _ => div_nonneg (sq_nonneg _) (hpos z a).le) (Finset.mem_univ a)
      have := lossy_priced_sd (α := 1) (β := β) (v := v) (b := b)
        (Finset.sum_nonneg fun a _ => div_nonneg (sq_nonneg _) (hpos z a).le : 0 ≤ blur x j0 z) ht one_pos (by linarith) hv hm
        (fun a => by rw [one_mul]; exact hlo z hz a) (hhi z hz (g n z)) (hz.2.2 _) (hg.le n z)
      rw [one_mul] at this; exact this)
    (fun n z hz => by
      obtain ⟨p, _, hp, _⟩ := hz.1
      exact blur_drift hv hdis ⟨p, hp⟩ hz.2.1 (hpos z) _ (hlo z hz _) (hhi z hz _))
    start N π
  rw [hsum, zero_add] at h
  exact h

end Disjoint

end Diagonal

/-! ### Behaviours that share features: the price in terms of a measured overlap -/

section Overlap

open scoped Classical

variable {x : A → k → ℝ} {l0 : k → ℝ} {v b q t f ω : ℝ} {j0 : m}

/-- How much two behaviours overlap in the eyes of a diagonal memory: `0` if they share no feature, `1` if they are the same. -/
noncomputable def shared (x : A → k → ℝ) (l : Matrix k k ℝ × (k → ℝ)) (d a : A) : ℝ :=
  (∑ i, l.1 i i * |x d i * x a i|) ^ 2 / (var' x l d * var' x l a)

/-- The total overlap of a behaviour with all the others. The agent can read it from its own memory at any time. -/
noncomputable def overlap (x : A → k → ℝ) (l : Matrix k k ℝ × (k → ℝ)) (a : A) : ℝ := ∑ d ∈ Finset.univ.erase a, shared x l d a

/-- The errors of the lossy means in units of the lossy variances. -/
noncomputable def blur' (x : A → k → ℝ) (j0 : m) (z : Mem (Matrix k k ℝ × (k → ℝ)) k m) : ℝ := ∑ a, gap x j0 z a ^ 2 / var' x z.1 a

lemma var'_meas (x : A → k → ℝ) (a : A) : Measurable fun l : Matrix k k ℝ × (k → ℝ) => var' x l a :=
  meas_dot measurable_const (meas_mulVec measurable_fst measurable_const)

lemma blur'_meas (x : A → k → ℝ) (j0 : m) : Measurable (blur' x j0) :=
  Finset.measurable_sum _ fun a _ => ((gap_meas x j0 a).pow_const 2).div ((var'_meas x a).comp measurable_fst)

/-- What one write does to the error of a mean. `y - c` is the surprise under the exact belief. -/
lemma gap_upd {keep : Matrix k k ℝ → Matrix k k ℝ} {hkeep : Measurable keep} (hv : 0 < v) (z : Mem (Matrix k k ℝ × (k → ℝ)) k m)
    (a d : A) (y : m → ℝ) :
    gap x j0 ((model (lossy keep hkeep x j0 v hv)).upd z a y) d =
      gap x j0 z d - gap x j0 z a * (x d ⬝ᵥ z.1.1 *ᵥ x a / (v + var' x z.1 a))
        + (x d ⬝ᵥ z.1.1 *ᵥ x a / (v + var' x z.1 a) - x d ⬝ᵥ z.2.1.1 *ᵥ x a / (v + var x z a))
          * (y j0 - x a ⬝ᵥ fun i => z.2.2 i j0) := by
  set D := model (lossy keep hkeep x j0 v hv)
  have h3 : mean' x (D.upd z a y).1 d = mean' x z.1 d + (y j0 - x a ⬝ᵥ z.1.2) * (x d ⬝ᵥ z.1.1 *ᵥ x a / (v + var' x z.1 a)) := by
    change x d ⬝ᵥ (z.1.2 + (y j0 - x a ⬝ᵥ z.1.2) • Belief.gain v z.1.1 (x a)) = _
    rw [dotProduct_add, dotProduct_smul, dot_gain]; rfl
  have h4 : paid x j0 (D.upd z a y) d = paid x j0 z d
      + (y j0 - x a ⬝ᵥ fun i => z.2.2 i j0) * (x d ⬝ᵥ z.2.1.1 *ᵥ x a / (v + var x z a)) := by
    change x d ⬝ᵥ (fun i => Belief.stepS v (x a) y z.2.1.1 z.2.2 i j0) = _
    rw [Belief.stepS_col, dotProduct_add, dotProduct_smul, dot_gain]; rfl
  have h5 : y j0 - x a ⬝ᵥ z.1.2 = (y j0 - x a ⬝ᵥ fun i => z.2.2 i j0) - gap x j0 z a := by
    change _ = (y j0 - x a ⬝ᵥ fun i => z.2.2 i j0) - (x a ⬝ᵥ z.1.2 - x a ⬝ᵥ fun i => z.2.2 i j0); ring
  change mean' x (D.upd z a y).1 d - paid x j0 (D.upd z a y) d = _
  rw [h3, h4, h5, show gap x j0 z d = mean' x z.1 d - paid x j0 z d from rfl]; ring

/-- **The error of a lossy mean after one more write, on average.** The error already there is carried over, and mixed with the error
of the behaviour played. The outcome adds its variance times the squared difference of the two gains, whatever the write is. -/
theorem gap_sq_mean {keep : Matrix k k ℝ → Matrix k k ℝ} {hkeep : Measurable keep} (hv : 0 < v)
    (z : Mem (Matrix k k ℝ × (k → ℝ)) k m) (a d : A) :
    let D := model (lossy keep hkeep x j0 v hv)
    Integrable (fun y => gap x j0 (D.upd z a y) d ^ 2 * D.pred z a y) ∧
      ∫ y, gap x j0 (D.upd z a y) d ^ 2 * D.pred z a y =
        (gap x j0 z d - gap x j0 z a * (x d ⬝ᵥ z.1.1 *ᵥ x a / (v + var' x z.1 a))) ^ 2
          + (x d ⬝ᵥ z.1.1 *ᵥ x a / (v + var' x z.1 a) - x d ⬝ᵥ z.2.1.1 *ᵥ x a / (v + var x z a)) ^ 2 * (v + var x z a) := by
  intro D
  set u := gap x j0 z d - gap x j0 z a * (x d ⬝ᵥ z.1.1 *ᵥ x a / (v + var' x z.1 a))
  set w := x d ⬝ᵥ z.1.1 *ᵥ x a / (v + var' x z.1 a) - x d ⬝ᵥ z.2.1.1 *ᵥ x a / (v + var x z a)
  have e : ∀ y, gap x j0 (D.upd z a y) d ^ 2 = u ^ 2 + 2 * u * w * (y j0 - x a ⬝ᵥ fun i => z.2.2 i j0)
      + w ^ 2 * (y j0 - x a ⬝ᵥ fun i => z.2.2 i j0) ^ 2 := fun y => by rw [gap_upd hv]; ring
  simp only [e]
  exact pred_quadratic (φ := x a) hv z.2.1.2 z.2.2 j0 (u ^ 2) (2 * u * w) (w ^ 2)

lemma young_sq (a b : ℝ) {κ : ℝ} (hκ : 0 < κ) : (a - b) ^ 2 ≤ (1 + κ) * a ^ 2 + (1 + 1 / κ) * b ^ 2 := by
  have h : (1 + κ) * a ^ 2 + (1 + 1 / κ) * b ^ 2 - (a - b) ^ 2 = (κ * a + b) ^ 2 / κ := by field_simp; ring
  have : 0 ≤ (κ * a + b) ^ 2 / κ := by positivity
  linarith

/-- The error carried over to a behaviour not played. `V` is its lossy variance, `s'` that of the behaviour played, `o` the overlap. -/
lemma carry_arith {D Da V Q s' o r : ℝ} (hω : 0 < ω) (hω1 : ω ≤ 1 / 4) (hV : 0 < V) (hs' : 0 < s') (ho : 0 ≤ o) (hr0 : 0 < r)
    (hr1 : r ≤ 1) (hQ : s' * Q ^ 2 ≤ r ^ 2 * (o * V)) :
    (D - Da * Q) ^ 2 ≤ V * ((1 + 4 * ω * r) * (D ^ 2 / V) + r * o * (Da ^ 2 / s') / (2 * ω)) := by
  have hUa0 : 0 ≤ Da ^ 2 / s' := by positivity
  have y1 := young_sq D (Da * Q) (by positivity : 0 < 4 * ω * r)
  have y2 : (Da * Q) ^ 2 ≤ r ^ 2 * (o * V) * (Da ^ 2 / s') := by
    calc (Da * Q) ^ 2 = s' * Q ^ 2 * (Da ^ 2 / s') := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_right hQ hUa0
  have y3 : (1 + 1 / (4 * ω * r)) * (r ^ 2 * (o * V) * (Da ^ 2 / s')) ≤ V * (r * o * (Da ^ 2 / s') / (2 * ω)) := by
    generalize Da ^ 2 / s' = U at hUa0 ⊢
    have e : (1 + 1 / (4 * ω * r)) * (r ^ 2 * (o * V) * U) = r * (o * V * U) * ((4 * ω * r + 1) / (4 * ω)) := by field_simp
    have e' : V * (r * o * U / (2 * ω)) = r * (o * V * U) * (2 / (4 * ω)) := by field_simp; ring
    rw [e, e']
    refine mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right ?_ (by positivity)) (by positivity)
    nlinarith
  have y4 := mul_le_mul_of_nonneg_left y2 (by positivity : 0 ≤ 1 + 1 / (4 * ω * r))
  have e : V * ((1 + 4 * ω * r) * (D ^ 2 / V)) = (1 + 4 * ω * r) * D ^ 2 := by field_simp
  rw [mul_add, e]; linarith

/-- The noise the outcome adds. `W, s` are exact variances, `K, c` the lossy and the exact covariance with the behaviour played. -/
lemma noise_arith {V W K c s s' o : ℝ} (hv : 0 < v) (hf : 0 < f) (hf1 : f ≤ 1) (hV : 0 < V) (hs' : 0 < s') (hs : 0 ≤ s)
    (ho1 : o ≤ 1 / 4) (hK : K ^ 2 ≤ o * (V * s')) (hc : c ^ 2 ≤ W * s) (hW : f * W ≤ V) (hss : f * s ≤ s') :
    (K / (v + s') - c / (v + s)) ^ 2 * (v + s) ≤ V * (5 / 2 / f ^ 2 * (s' / (v + s'))) := by
  have hsr : s / (v + s) ≤ s' / (v + s') / f := by
    rw [div_div, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_nonneg hs hv.le, mul_nonneg hs hs'.le, mul_le_mul_of_nonneg_left hf1 (mul_nonneg hs hs'.le)]
  have hvs : v + s ≤ (v + s') / f := by
    rw [le_div_iff₀ hf]; nlinarith
  have y1 : (K / (v + s') - c / (v + s)) ^ 2 * (v + s) ≤ 2 * ((K / (v + s')) ^ 2 * (v + s)) + 2 * (c ^ 2 / (v + s)) := by
    have e : c ^ 2 / (v + s) = (c / (v + s)) ^ 2 * (v + s) := by field_simp
    rw [e]; nlinarith [mul_nonneg (sq_nonneg (K / (v + s') + c / (v + s))) (by positivity : 0 ≤ v + s)]
  have y2 : (K / (v + s')) ^ 2 * (v + s) ≤ V * (o * (s' / (v + s')) / f) := by
    calc (K / (v + s')) ^ 2 * (v + s) ≤ (K / (v + s')) ^ 2 * ((v + s') / f) := mul_le_mul_of_nonneg_left hvs (sq_nonneg _)
      _ = K ^ 2 / ((v + s') * f) := by field_simp
      _ ≤ o * (V * s') / ((v + s') * f) := div_le_div_of_nonneg_right hK (by positivity)
      _ = _ := by field_simp
  have y3 : c ^ 2 / (v + s) ≤ V * (s' / (v + s') / f ^ 2) := by
    calc c ^ 2 / (v + s) ≤ W * s / (v + s) := div_le_div_of_nonneg_right hc (by positivity)
      _ = W * (s / (v + s)) := by ring
      _ ≤ V / f * (s' / (v + s') / f) := mul_le_mul (by rw [le_div_iff₀ hf]; linarith) hsr (by positivity) (by positivity)
      _ = _ := by field_simp
  have hr0 : 0 ≤ s' / (v + s') := by positivity
  generalize s' / (v + s') = r at y2 y3 hr0 ⊢
  have y4 : o * r / f ≤ 1 / 4 * (r / f ^ 2) := by
    have : o * r / f = o * f * (r / f ^ 2) := by field_simp
    rw [this]; refine mul_le_mul_of_nonneg_right ?_ (by positivity); nlinarith
  have y5 := mul_le_mul_of_nonneg_left y4 hV.le
  have e : V * (5 / 2 / f ^ 2 * r) = 2 * (V * (1 / 4 * (r / f ^ 2))) + 2 * (V * (r / f ^ 2)) := by ring
  linarith

/-- Both, over what is left of the lossy variance after the write. -/
lemma cross_arith {D Da V V' W K c s s' o : ℝ} (hv : 0 < v) (hf : 0 < f) (hf1 : f ≤ 1) (hω : 0 < ω) (hω1 : ω ≤ 1 / 4)
    (hV : 0 < V) (hs' : 0 < s') (hs : 0 ≤ s) (ho : 0 ≤ o) (hoω : o ≤ ω) (hK : K ^ 2 ≤ o * (V * s')) (hc : c ^ 2 ≤ W * s)
    (hW : f * W ≤ V) (hss : f * s ≤ s') (hV' : V * (1 - s' / (v + s') * o) ≤ V') :
    ((D - Da * (K / (v + s'))) ^ 2 + (K / (v + s') - c / (v + s)) ^ 2 * (v + s)) / V'
      ≤ (1 + 8 * ω * (s' / (v + s'))) * (D ^ 2 / V) + s' / (v + s') * o * (Da ^ 2 / s') * (2 / (3 * ω))
        + 4 / f ^ 2 * (s' / (v + s')) := by
  have hr0 : 0 < s' / (v + s') := by positivity
  have hr1 : s' / (v + s') ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have hQ : s' * (K / (v + s')) ^ 2 ≤ (s' / (v + s')) ^ 2 * (o * V) := by
    have e : s' * (K / (v + s')) ^ 2 = s' / (v + s') ^ 2 * K ^ 2 := by field_simp
    have e' : (s' / (v + s')) ^ 2 * (o * V) = s' / (v + s') ^ 2 * (o * (V * s')) := by field_simp
    rw [e, e']; exact mul_le_mul_of_nonneg_left hK (by positivity)
  have p1 := carry_arith (D := D) (Da := Da) hω hω1 hV hs' ho hr0 hr1 hQ
  have p2 := noise_arith hv hf hf1 hV hs' hs (hoω.trans hω1) hK hc hW hss
  have hU0 : 0 ≤ D ^ 2 / V := by positivity
  have hUa0 : 0 ≤ Da ^ 2 / s' := by positivity
  have p := add_le_add p1 p2
  rw [← mul_add] at p
  generalize (D - Da * (K / (v + s'))) ^ 2 + (K / (v + s') - c / (v + s)) ^ 2 * (v + s) = T at p ⊢
  generalize D ^ 2 / V = U at p hU0 ⊢
  generalize Da ^ 2 / s' = Ua at p hUa0 ⊢
  generalize s' / (v + s') = r at p hr0 hr1 hV' ⊢
  have hro : r * o ≤ r * ω := mul_le_mul_of_nonneg_left hoω hr0.le
  have hro1 : r * ω ≤ 1 / 4 := by nlinarith
  have hVV : V * (1 - r * ω) ≤ V' := le_trans (mul_le_mul_of_nonneg_left (by linarith) hV.le) hV'
  have hV0 : 0 < V * (1 - r * ω) := mul_pos hV (by linarith)
  rw [div_le_iff₀ (hV0.trans_le hVV)]
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hVV (by positivity))
  refine p.trans ?_
  have e : ((1 + 8 * ω * r) * U + r * o * Ua * (2 / (3 * ω)) + 4 / f ^ 2 * r) * (V * (1 - r * ω))
      = V * (((1 + 8 * ω * r) * (1 - r * ω)) * U + (r * o * Ua / (2 * ω)) * (4 / 3 * (1 - r * ω)) + r / f ^ 2 * (4 * (1 - r * ω))) := by
    have e1 : r * o * Ua * (2 / (3 * ω)) = r * o * Ua / (2 * ω) * (4 / 3) := by field_simp; ring
    rw [e1]; ring
  rw [e]
  refine mul_le_mul_of_nonneg_left (add_le_add (add_le_add ?_ ?_) ?_) hV.le
  · refine mul_le_mul_of_nonneg_right ?_ hU0
    nlinarith [mul_pos hω hr0]
  · exact le_mul_of_one_le_right (by positivity) (by linarith)
  · have : 5 / 2 / f ^ 2 * r = r / f ^ 2 * (5 / 2) := by ring
    rw [this]; exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)

/-- The behaviour played itself: what is learned about it pays for what it disturbs elsewhere. -/
lemma own_arith {D V' s s' : ℝ} (hv : 0 < v) (hf : 0 < f) (hf1 : f ≤ 1) (hs' : 0 < s') (hs : 0 ≤ s) (hss : f * s ≤ s')
    (hV' : s' * (1 - s' / (v + s')) ≤ V') :
    ((D - D * (s' / (v + s'))) ^ 2 + (s' / (v + s') - s / (v + s)) ^ 2 * (v + s)) / V'
      ≤ (1 - s' / (v + s')) * (D ^ 2 / s') + 4 / f ^ 2 * (s' / (v + s')) := by
  have e0 : s' * (1 - s' / (v + s')) = s' * v / (v + s') := by field_simp; ring
  rw [e0] at hV'
  have h0 : 0 < s' * v / (v + s') := by positivity
  refine (div_le_div_of_nonneg_left (by positivity) h0 hV').trans ?_
  have h1 : (s' - s) ^ 2 ≤ s' ^ 2 / f ^ 2 := by
    rw [le_div_iff₀ (by positivity), ← mul_pow]
    refine sq_le_sq' ?_ ?_ <;> nlinarith
  have e : ((D - D * (s' / (v + s'))) ^ 2 + (s' / (v + s') - s / (v + s)) ^ 2 * (v + s)) / (s' * v / (v + s'))
      = (1 - s' / (v + s')) * (D ^ 2 / s') + v * (s' - s) ^ 2 / ((v + s) * (v + s') * s') := by
    field_simp; ring
  rw [e]
  refine add_le_add_right ?_ _
  calc v * (s' - s) ^ 2 / ((v + s) * (v + s') * s') ≤ v * (s' ^ 2 / f ^ 2) / ((v + s) * (v + s') * s') := by gcongr
    _ = v / (v + s) * (1 / f ^ 2 * (s' / (v + s'))) := by field_simp
    _ ≤ 1 * (4 / f ^ 2 * (s' / (v + s'))) := by
        refine mul_le_mul ((div_le_one (by positivity)).2 (by linarith)) ?_ (by positivity) zero_le_one
        gcongr; norm_num
    _ = _ := one_mul _

lemma step_diag (v : ℝ) (p φ : k → ℝ) (i : k) :
    Belief.stepP v φ (diagonal p) i i = p i - (p i * φ i) ^ 2 / (v + ∑ i, p i * φ i ^ 2) := by
  rw [Belief.stepP, Belief.kda, Matrix.sub_mul, Matrix.one_mul, vecMulVec_mul]
  simp only [Matrix.add_apply, Matrix.sub_apply, vecMulVec_apply, diagonal_apply_eq, vecMul_diagonal, Belief.gain, Belief.spread,
    form_diag, Pi.smul_apply, mulVec_diagonal, smul_eq_mul, Pi.zero_apply, mul_zero, add_zero]
  ring

lemma shared_nonneg {l : Matrix k k ℝ × (k → ℝ)} (hpos : ∀ a, 0 < var' x l a) (d a : A) : 0 ≤ shared x l d a :=
  div_nonneg (sq_nonneg _) (mul_pos (hpos d) (hpos a)).le

/-- The overlap bounds the lossy covariance, and what a write for `a` takes from the lossy variance of `d`. -/
lemma shared_spec {p : k → ℝ} (hp : ∀ i, 0 < p i) {l : Matrix k k ℝ × (k → ℝ)} (hl : l.1 = diagonal p)
    (hv : 0 < v) (hpos : ∀ a, 0 < var' x l a) (d a : A) :
    (x d ⬝ᵥ l.1 *ᵥ x a) ^ 2 ≤ shared x l d a * (var' x l d * var' x l a) ∧
      var' x l d * (1 - var' x l a / (v + var' x l a) * shared x l d a) ≤ x d ⬝ᵥ diagPart (Belief.stepP v (x a) l.1) *ᵥ x d := by
  have hd := hpos d
  have ha := hpos a
  have e : shared x l d a * (var' x l d * var' x l a) = (∑ i, p i * |x d i * x a i|) ^ 2 := by
    rw [shared, div_mul_cancel₀ _ (mul_pos hd ha).ne', hl]; simp only [diagonal_apply_eq]
  have h0 : ∀ i ∈ Finset.univ, 0 ≤ p i * |x d i * x a i| := fun i _ => mul_nonneg (hp i).le (abs_nonneg _)
  constructor
  · rw [e, hl]
    simp only [dotProduct, mulVec_diagonal]
    refine sq_le_sq.2 ?_
    rw [abs_of_nonneg (Finset.sum_nonneg h0)]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => le_of_eq ?_)
    rw [mul_left_comm, abs_mul, abs_of_pos (hp i)]
  · have ea : var' x l a = ∑ i, p i * x a i ^ 2 := by rw [var', hl, form_diag]
    have ed : var' x l d = ∑ i, p i * x d i ^ 2 := by rw [var', hl, form_diag]
    have h1 : ∑ i, (p i * |x d i * x a i|) ^ 2 ≤ (∑ i, p i * |x d i * x a i|) ^ 2 := Finset.sum_sq_le_sq_sum_of_nonneg h0
    have h2 : x d ⬝ᵥ diagPart (Belief.stepP v (x a) l.1) *ᵥ x d
        = var' x l d - (∑ i, (p i * |x d i * x a i|) ^ 2) / (v + var' x l a) := by
      rw [diagPart, form_diag, hl, ed, ea, Finset.sum_div, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [step_diag, mul_pow (p i) |x d i * x a i|, sq_abs]; ring
    rw [h2]
    have h3 : var' x l d * (1 - var' x l a / (v + var' x l a) * shared x l d a)
        = var' x l d - shared x l d a * (var' x l d * var' x l a) / (v + var' x l a) := by ring
    rw [h3, e]
    exact sub_le_sub_left (div_le_div_of_nonneg_right h1 (by positivity)) _

/-- **The drift of the readout error under overlap.** One write multiplies the error, on average, by at most `1 + 8 ω r` and adds at
most `4 |A| r / f²`. Here `ω` bounds the overlap, `f` is how much of the exact variance the memory still reports, and `r < 1` is the
share of the surprise that the write takes in. -/
theorem overlap_drift (hv : 0 < v) (hf : 0 < f) (hf1 : f ≤ 1) (hω : 0 < ω) (hω1 : ω ≤ 1 / 4) {z : Mem (Matrix k k ℝ × (k → ℝ)) k m}
    (hdiag : ∃ p, (∀ i, 0 < p i) ∧ z.1.1 = diagonal p) (hpos : ∀ a, 0 < var' x z.1 a) (hlo : ∀ a, f * var x z a ≤ var' x z.1 a)
    (a : A) (ho : overlap x z.1 a ≤ ω) :
    let D := model (lossy diagPart diagPart_meas x j0 v hv)
    let r := var' x z.1 a / (v + var' x z.1 a)
    Integrable (fun y => blur' x j0 (D.upd z a y) * D.pred z a y) ∧
      ∫ y, blur' x j0 (D.upd z a y) * D.pred z a y ≤ (1 + 8 * ω * r) * blur' x j0 z + 4 * Fintype.card A / f ^ 2 * r := by
  intro D r
  obtain ⟨p, hp, hz⟩ := hdiag
  let V' : A → ℝ := fun d => x d ⬝ᵥ diagPart (Belief.stepP v (x a) z.1.1) *ᵥ x d
  have h := fun d => gap_sq_mean (x := x) (j0 := j0) (hkeep := diagPart_meas) hv z a d
  have e : ∀ y, blur' x j0 (D.upd z a y) * D.pred z a y = ∑ d, gap x j0 (D.upd z a y) d ^ 2 * D.pred z a y / V' d := fun y => by
    rw [blur', Finset.sum_mul]
    refine Finset.sum_congr rfl fun d _ => ?_
    change gap x j0 (D.upd z a y) d ^ 2 / V' d * _ = _
    ring
  simp only [e]
  refine ⟨integrable_finsetSum _ fun d _ => (h d).1.div_const _, ?_⟩
  rw [integral_finsetSum _ fun d _ => (h d).1.div_const _]
  simp only [integral_div]
  have hs' := hpos a
  have hs := var_nonneg x z a
  have hr0 : 0 < r := div_pos hs' (by positivity)
  set Ua := gap x j0 z a ^ 2 / var' x z.1 a with hUa
  have hUa0 : 0 ≤ Ua := by positivity
  have hother : ∀ d ∈ Finset.univ.erase a, (∫ y, gap x j0 (D.upd z a y) d ^ 2 * D.pred z a y) / V' d
      ≤ (1 + 8 * ω * r) * (gap x j0 z d ^ 2 / var' x z.1 d) + shared x z.1 d a * (r * Ua * (2 / (3 * ω))) + 4 / f ^ 2 * r := fun d hd => by
    have h1 := shared_spec (v := v) hp hz hv hpos d a
    have h2 : shared x z.1 d a ≤ ω := (Finset.single_le_sum (f := fun d => shared x z.1 d a)
      (fun d _ => shared_nonneg hpos d a) hd).trans ho
    rw [(h d).2]
    refine (cross_arith hv hf hf1 hω hω1 (hpos d) hs' hs (shared_nonneg hpos d a) h2 h1.1 (form_sq_le z.2.1.2 (x d) (x a)) (hlo d)
      (hlo a) h1.2).trans (le_of_eq ?_)
    ring
  have hown : (∫ y, gap x j0 (D.upd z a y) a ^ 2 * D.pred z a y) / V' a ≤ (1 - r) * Ua + 4 / f ^ 2 * r := by
    have h1 := (shared_spec (v := v) hp hz hv hpos a a).2
    have h2 : shared x z.1 a a = 1 := by
      have : ∑ i, z.1.1 i i * |x a i * x a i| = var' x z.1 a := by
        rw [var', hz, form_diag]
        exact Finset.sum_congr rfl fun i _ => by rw [diagonal_apply_eq, abs_mul_self, sq]
      rw [shared, this, sq]; exact div_self (mul_pos hs' hs').ne'
    rw [h2, mul_one] at h1
    rw [(h a).2]
    exact own_arith hv hf hf1 hs' hs (hlo a) h1
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ a)]
  refine (add_le_add (Finset.sum_le_sum hother) hown).trans ?_
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, Finset.sum_const, nsmul_eq_mul]
  have e1 : blur' x j0 z = ∑ d ∈ Finset.univ.erase a, gap x j0 z d ^ 2 / var' x z.1 d + Ua :=
    (Finset.sum_erase_add _ _ (Finset.mem_univ a)).symm
  have e2 : ((Finset.univ.erase a).card : ℝ) + 1 = Fintype.card A := by
    exact_mod_cast Finset.card_erase_add_one (Finset.mem_univ a)
  have h3 : (∑ d ∈ Finset.univ.erase a, shared x z.1 d a) * (r * Ua * (2 / (3 * ω))) ≤ r * Ua := by
    have : r * Ua * (2 / (3 * ω)) * ω = r * Ua * (2 / 3) := by field_simp
    have h4 := mul_le_mul_of_nonneg_right ho (by positivity : 0 ≤ r * Ua * (2 / (3 * ω)))
    have h5 : 0 ≤ r * Ua := by positivity
    unfold overlap at h4; linarith
  have h6 : 4 * (Fintype.card A : ℝ) / f ^ 2 * r = (Finset.univ.erase a).card * (4 / f ^ 2 * r) + 4 / f ^ 2 * r := by rw [← e2]; ring
  rw [e1, h6]
  have h7 : 0 ≤ 8 * ω * r * Ua := by positivity
  linarith

/-- What a diagonal memory can still take in over `n` episodes, when squared features are at most `X`. -/
noncomputable def reach (v X : ℝ) (n : ℕ) (P : Matrix k k ℝ) : ℝ := ∑ i, Real.log (1 + n * (X / v) * P i i)

lemma reach_nonneg {X : ℝ} (hv : 0 < v) (hX : 0 ≤ X) {P : Matrix k k ℝ} (hP : ∀ i, 0 < P i i) (n : ℕ) : 0 ≤ reach v X n P :=
  Finset.sum_nonneg fun i _ => Real.log_nonneg (le_add_of_nonneg_right (by have := hP i; positivity))

lemma reach_step {X : ℝ} (hv : 0 < v) {p φ : k → ℝ} (hp : ∀ i, 0 < p i) (hX : ∀ i, φ i ^ 2 ≤ X) (n : ℕ) :
    reach v X n (diagPart (Belief.stepP v φ (diagonal p))) + (φ ⬝ᵥ diagonal p *ᵥ φ) / (v + φ ⬝ᵥ diagonal p *ᵥ φ)
      ≤ reach v X (n + 1) (diagonal p) := by
  rw [form_diag, Finset.sum_div, reach, reach, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have hX0 : 0 ≤ X := (sq_nonneg _).trans (hX i)
  obtain ⟨h1, h2⟩ := diag_step (φ := φ) hv hp i
  set ρ := v + ∑ j ∈ Finset.univ.erase i, p j * φ j ^ 2 with hρ
  have hρv : v ≤ ρ := le_add_of_nonneg_right (Finset.sum_nonneg fun j _ => mul_nonneg (hp j).le (sq_nonneg _))
  have hρ0 : 0 < ρ := hv.trans_le hρv
  have es : v + ∑ j, p j * φ j ^ 2 = ρ + p i * φ i ^ 2 := by
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i), hρ, add_assoc]
  have hpi := hp i
  simp only [diagPart, diagonal_apply_eq]
  rw [es]
  set p' := Belief.stepP v φ (diagonal p) i i
  have e1 : p i = p' * (1 + p i * φ i ^ 2 / ρ) := by
    have : p' = ((p i)⁻¹ + φ i ^ 2 / ρ)⁻¹ := by rw [← h2, inv_inv]
    rw [this]; field_simp
  have hu : 0 < 1 + p i * φ i ^ 2 / ρ := by positivity
  have h3 : p i * φ i ^ 2 / (ρ + p i * φ i ^ 2) ≤ Real.log (1 + p i * φ i ^ 2 / ρ) := by
    have h := Real.one_sub_inv_le_log_of_pos hu
    have e : 1 - (1 + p i * φ i ^ 2 / ρ)⁻¹ = p i * φ i ^ 2 / (ρ + p i * φ i ^ 2) := by field_simp; ring
    rwa [e] at h
  have h4 : 0 < 1 + n * (X / v) * p' := by positivity
  refine (add_le_add_right h3 _).trans ?_
  rw [← Real.log_mul h4.ne' hu.ne']
  refine Real.log_le_log (by positivity) ?_
  have e2 : (1 + n * (X / v) * p') * (1 + p i * φ i ^ 2 / ρ) = 1 + p i * φ i ^ 2 / ρ + n * (X / v) * (p' * (1 + p i * φ i ^ 2 / ρ)) := by
    ring
  rw [e2, ← e1]
  have h5 : p i * φ i ^ 2 / ρ ≤ X / v * p i := by
    calc p i * φ i ^ 2 / ρ ≤ p i * X / v := by gcongr; exact hX i
      _ = _ := by ring
  push_cast; linarith

/-- The states a diagonal memory can reach while its overlap stays small. -/
structure Loose (x : A → k → ℝ) (l0 : k → ℝ) (v b ω : ℝ) (z : Mem (Matrix k k ℝ × (k → ℝ)) k m) : Prop where
  tracked : Tracked x l0 v b z
  small : ∀ a, overlap x z.1 a ≤ ω
  var_le : ∀ a, var x z a ≤ b

variable {g : ℕ → Mem (Matrix k k ℝ × (k → ℝ)) k m → A} {J : Mem (Matrix k k ℝ × (k → ℝ)) k m → Prop} {c η X : ℝ}

/-- **The own-path sum of the readout error of a diagonal memory.** It is finite, and at most
`n η exp (8 ω R) (Φ₀ + 4 |A| R / f²)`, with `R` the logarithmic `reach`. So each episode costs a power of `n` with exponent
`8 ω` times the number of features, times `η`. -/
theorem owed_overlap (hv : 0 < v) (hl : ∀ i, 0 < l0 i) (hb : ∀ a, ∑ i, x a i ^ 2 / l0 i ≤ b) (hq : 1 ≤ q)
    (hs : ∀ a, ((Finset.univ.filter fun i => x a i ≠ 0).card : ℝ) ≤ q) (hne : ∀ a, x a ≠ 0) (hX : ∀ a i, x a i ^ 2 ≤ X)
    (hf : 0 < f) (hf1 : f ≤ 1) (hpriv : ∀ a, Private x l0 f a) (hω : 0 < ω) (hω1 : ω ≤ 1 / 4) (hcc : 0 ≤ c) (hη : 0 ≤ η)
    (hg : ∀ n, Measurable (g n)) (hJ : ∀ z, J z → Loose x l0 v b ω z)
    (hJs : ∀ n z y, J z → J ((model (lossy diagPart diagPart_meas x j0 v hv)).upd z (g n z) y)) :
    let G := lossy (m := m) diagPart diagPart_meas x j0 v hv
    let e : ℕ → Mem (Matrix k k ℝ × (k → ℝ)) k m → ℝ := fun _ z => c + η * blur' x j0 z
    ∀ n z, J z →
      owed G g e n z ≤ n * c + n * η * (Real.exp (8 * ω * reach v X n z.1.1) *
        (blur' x j0 z + 4 * Fintype.card A / f ^ 2 * reach v X n z.1.1)) ∧
      Integrable fun y => owed G g e n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y := by
  intro G e
  have a0 := Classical.arbitrary A
  have hb0 : 0 ≤ b := (Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hl i).le).trans (hb a0)
  have hX0 : 0 ≤ X := (sq_nonneg _).trans (hX a0 (Classical.arbitrary k))
  -- what holds at every state in `J`
  have hpos : ∀ z, J z → (∃ p, (∀ i, 0 < p i) ∧ z.1.1 = diagonal p) ∧ (∀ a, 0 < var' x z.1 a) ∧ ∀ a, f * var x z a ≤ var' x z.1 a := by
    intro z hz
    have hT := (hJ z hz).tracked
    have hlo : ∀ a, f * var x z a ≤ var' x z.1 a := fun a => (diag_ratio hv hl hb0 hq hs hT a).1 hf.le (hpriv a)
    obtain ⟨p, _, hp, hp0, _⟩ := hT
    refine ⟨⟨p, fun i => (hp0 i).1, hp⟩, fun a => (mul_pos hf ?_).trans_le (hlo a), hlo⟩
    have := z.2.1.2.dotProduct_mulVec_pos (hne a)
    rw [star_trivial] at this; exact this
  have hR0 : ∀ z, J z → ∀ n, 0 ≤ reach v X n z.1.1 := fun z hz n => by
    obtain ⟨⟨p, hp, h⟩, _⟩ := hpos z hz
    exact reach_nonneg hv hX0 (fun i => by rw [h, diagonal_apply_eq]; exact hp i) n
  have hΦ0 : ∀ z, J z → 0 ≤ blur' x j0 z := fun z hz =>
    Finset.sum_nonneg fun a _ => div_nonneg (sq_nonneg _) ((hpos z hz).2.1 a).le
  set C : ℝ := 4 * Fintype.card A / f ^ 2 with hC
  have hC0 : 0 ≤ C := by positivity
  refine owed_le (fun _ => ((blur'_meas x j0).const_mul η).const_add c)
    (fun _ z hz => by have := hΦ0 z hz; positivity) hg hJs (fun z hz => by simp) fun n z hz => ?_
  set a := g (n + 1) z
  obtain ⟨hdiag, hV, hlo⟩ := hpos z hz
  obtain ⟨d1, d2⟩ := overlap_drift (j0 := j0) hv hf hf1 hω hω1 hdiag hV hlo a ((hJ z hz).small a)
  obtain ⟨p, hp, hz1⟩ := hdiag
  set r := var' x z.1 a / (v + var' x z.1 a) with hr
  have hr0 : 0 ≤ r := div_nonneg (hV a).le (by have := hV a; positivity)
  set R := reach v X (n + 1) z.1.1 with hR
  set R' := reach v X n (diagPart (Belief.stepP v (x a) z.1.1)) with hR'
  have hstep : R' + r ≤ R := by
    have := reach_step (X := X) hv hp (hX a) n
    rwa [← hz1] at this
  have hR'0 : 0 ≤ R' := hR0 _ (hJs (n + 1) z 0 hz) n
  have hΦ := hΦ0 z hz
  have hp := Belief.pred_integral (φ := G.φ z.1 a) G.v_pos z.2.1.2 z.2.2
  have hp1 : Integrable ((model G).pred z a) := hp.1
  have hp2 : ∫ y, (model G).pred z a y = 1 := hp.2
  have e2 : ∀ y, (n * c + n * η * (Real.exp (8 * ω * reach v X n ((model G).upd z a y).1.1) *
      (blur' x j0 ((model G).upd z a y) + C * reach v X n ((model G).upd z a y).1.1))) * (model G).pred z a y
      = (n * c + n * η * (Real.exp (8 * ω * R') * (C * R'))) * (model G).pred z a y
        + n * η * Real.exp (8 * ω * R') * (blur' x j0 ((model G).upd z a y) * (model G).pred z a y) := fun y => by
    change (n * c + n * η * (Real.exp (8 * ω * R') * (blur' x j0 ((model G).upd z a y) + C * R'))) * (model G).pred z a y = _
    ring
  simp only [e2]
  refine ⟨(hp1.const_mul _).add (d1.const_mul _), ?_⟩
  rw [integral_add (hp1.const_mul _) (d1.const_mul _), integral_const_mul, integral_const_mul, hp2]
  -- one step: the factor `1 + 8 ω r` and the drop of `reach` cancel
  have h1 : Real.exp (8 * ω * R') * (1 + 8 * ω * r) ≤ Real.exp (8 * ω * R) := by
    have h2 := Real.add_one_le_exp (8 * ω * r)
    calc _ ≤ Real.exp (8 * ω * R') * Real.exp (8 * ω * r) := mul_le_mul_of_nonneg_left (by linarith) (Real.exp_pos _).le
      _ = Real.exp (8 * ω * (R' + r)) := by rw [← Real.exp_add]; ring_nf
      _ ≤ _ := Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left hstep (by positivity))
  have h2 : Real.exp (8 * ω * R') ≤ Real.exp (8 * ω * R) :=
    Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left (by linarith) (by positivity))
  have h3 : Real.exp (8 * ω * R') * ((∫ y, blur' x j0 ((model G).upd z a y) * (model G).pred z a y) + C * R')
      ≤ Real.exp (8 * ω * R) * (blur' x j0 z + C * R) := by
    calc _ ≤ Real.exp (8 * ω * R') * (((1 + 8 * ω * r) * blur' x j0 z + C * r) + C * R') :=
          mul_le_mul_of_nonneg_left (add_le_add_left d2 _) (Real.exp_pos _).le
      _ = Real.exp (8 * ω * R') * (1 + 8 * ω * r) * blur' x j0 z + Real.exp (8 * ω * R') * (C * (R' + r)) := by ring
      _ ≤ Real.exp (8 * ω * R) * blur' x j0 z + Real.exp (8 * ω * R) * (C * R) :=
          add_le_add (mul_le_mul_of_nonneg_right h1 hΦ)
            (mul_le_mul h2 (mul_le_mul_of_nonneg_left hstep hC0) (by positivity) (Real.exp_pos _).le)
      _ = _ := by ring
  have h4 : blur' x j0 z ≤ Real.exp (8 * ω * R) * (blur' x j0 z + C * R) := by
    have h5 : 1 ≤ Real.exp (8 * ω * R) := Real.one_le_exp (by have := hR0 z hz (n + 1); positivity)
    have h6 : 0 ≤ C * R := mul_nonneg hC0 (hR0 z hz (n + 1))
    nlinarith
  have h5 := mul_le_mul_of_nonneg_left h3 (by positivity : (0 : ℝ) ≤ n * η)
  have h6 := mul_le_mul_of_nonneg_left h4 hη
  change c + η * blur' x j0 z + _ ≤ _
  push_cast
  linarith

/-- **The diagonal write under partial overlap.** Behaviours may share features, as long as the overlap read from the memory stays at
most `ω ≤ 1/4` along the agent's path, and every behaviour keeps a private share `f` of its prior variance. `β = q (1 + b / v)`.
The loss against any policy is that of the exact memory up to constants, plus `N / t` times a power of `N` with exponent
`8 ω` times the number of features. -/
theorem overlap_loss (hv : 0 < v) (hl : ∀ i, 0 < l0 i) (hb : ∀ a, ∑ i, x a i ^ 2 / l0 i ≤ b) (hq : 1 ≤ q)
    (hs : ∀ a, ((Finset.univ.filter fun i => x a i ≠ 0).card : ℝ) ≤ q) (hne : ∀ a, x a ≠ 0) (hX : ∀ a i, x a i ^ 2 ≤ X)
    {L : ℝ} (hL : ∀ a, x a ⬝ᵥ x a ≤ L) (hf : 0 < f) (hf1 : f ≤ 1) (hpriv : ∀ a, Private x l0 f a) (hω : 0 < ω) (hω1 : ω ≤ 1 / 4)
    (ht : 0 < t) (hg : IsGreedy (fun _ z => index' x t z.1) g) (hJ : ∀ z, J z → Loose x l0 v b ω z)
    (hJs : ∀ n z y, J z → J ((model (lossy diagPart diagPart_meas x j0 v hv)).upd z (g n z) y))
    {z0 : Mem (Matrix k k ℝ × (k → ℝ)) k m} (hz0 : J z0) (h0 : z0.1.2 = fun i => z0.2.2 i j0) (N : ℕ) (π : Policy A (m → ℝ)) :
    let D := model (lossy diagPart diagPart_meas x j0 v hv)
    let β := q * (1 + b / v)
    let R' := reach v X N z0.1.1
    D.bayesReturn (fun y => y j0) 1 z0 N π - D.bayesReturn (fun y => y j0) 1 z0 N (D.play z0 N g hg.meas)
      ≤ N * (2 * (Real.log (Fintype.card A) + 1) / (f * t)) + (β + f / 2) * (t / 2) * (v + b) * room v L N z0.2.1.1
        + N * (2 * β / (f * t)) * (Real.exp (8 * ω * R') * (4 * Fintype.card A / f ^ 2 * R')) := by
  intro D β R'
  have a0 := Classical.arbitrary A
  have hb0 : 0 ≤ b := (Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hl i).le).trans (hb a0)
  have hβ : 0 ≤ β := by positivity
  have hL0 : 0 ≤ L := (by simpa using dotProduct_star_self_nonneg (x a0) : 0 ≤ x a0 ⬝ᵥ x a0).trans (hL a0)
  have hlog : 0 ≤ Real.log (Fintype.card A) := Real.log_natCast_nonneg _
  have hB : ∀ (l : Matrix k k ℝ × (k → ℝ)) (a : A) (i : k), |(lossy diagPart diagPart_meas x j0 v hv).φ l a i| ≤ ∑ a, ∑ i, |x a i| :=
    fun l a i => (Finset.single_le_sum (f := fun i => |x a i|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)).trans
      (Finset.single_le_sum (f := fun a => ∑ i, |x a i|) (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (Finset.mem_univ a))
  have ho := owed_overlap (j0 := j0) (c := 2 * (Real.log (Fintype.card A) + 1) / (f * t)) (η := 2 * β / (f * t)) hv hl hb hq hs hne hX
    hf hf1 hpriv hω hω1 (by positivity) (by positivity) hg.meas hJ hJs
  have h := owed_loss (j0 := j0) (G := lossy diagPart diagPart_meas x j0 v hv) (lam := (β + f / 2) * (t / 2) * (v + b))
    (fun _ _ => rfl) hB (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) hL hL0 (by positivity) hg.meas hJs
    (fun n z hz => by
      have hT := (hJ z hz).tracked
      have hr := fun a => diag_ratio (f := f) hv hl hb0 hq hs hT a
      have hvar : ∀ a, 0 < var x z a := fun a => by
        have := z.2.1.2.dotProduct_mulVec_pos (hne a)
        rw [star_trivial] at this; exact this
      have hpos : ∀ a, 0 < var' x z.1 a := fun a => (mul_pos hf (hvar a)).trans_le ((hr a).1 hf.le (hpriv a))
      have hΦ : 0 ≤ blur' x j0 z := Finset.sum_nonneg fun a _ => div_nonneg (sq_nonneg _) (hpos a).le
      have hm : ∀ a, (mean' x z.1 a - paid x j0 z a) ^ 2 ≤ β * blur' x j0 z * var x z a := fun a => by
        have h1 : gap x j0 z a ^ 2 ≤ blur' x j0 z * var' x z.1 a := by
          rw [← div_le_iff₀ (hpos a)]
          exact Finset.single_le_sum (f := fun a => gap x j0 z a ^ 2 / var' x z.1 a)
            (fun a _ => div_nonneg (sq_nonneg _) (hpos a).le) (Finset.mem_univ a)
        refine h1.trans ((mul_le_mul_of_nonneg_left (hr a).2 hΦ).trans (le_of_eq ?_)); ring
      have := lossy_priced_sd (α := f) (β := β) (v := v) (b := b) (mul_nonneg hβ hΦ) ht hf hβ hv hm (fun a => (hr a).1 hf.le (hpriv a))
        (hr (g n z)).2 ((hJ z hz).var_le _) (hg.le n z)
      have e : 2 / (f * t) * (β * blur' x j0 z) = 2 * β / (f * t) * blur' x j0 z := by ring
      rw [e] at this
      exact this.trans (le_of_eq (add_right_comm _ _ _)))
    (fun n z hz => (ho n z hz).2) hz0 N π
  have h1 := (ho N z0 hz0).1
  have h2 : blur' x j0 z0 = 0 := by
    refine Finset.sum_eq_zero fun a _ => ?_
    have : gap x j0 z0 a = 0 := by rw [gap, mean', paid, h0, sub_self]
    rw [this]; simp
  rw [h2, zero_add] at h1
  refine h.trans ((add_le_add_left h1 _).trans (le_of_eq ?_))
  change _ + _ * room v L N z0.2.1.1 = _ + _ * (_ * (_ * reach v X N z0.1.1))
  ring

/-! The two conditions on the path follow from one condition on the features: each behaviour has many more features of its own than
features it shares, and the shared ones are not much stronger. -/

/-- The features only `a` uses, and those it uses together with others. -/
noncomputable def own (x : A → k → ℝ) (a : A) : Finset k := Finset.univ.filter fun i => x a i ≠ 0 ∧ ∀ c, c ≠ a → x c i = 0
noncomputable def common (x : A → k → ℝ) (a : A) : Finset k := Finset.univ.filter fun i => x a i ≠ 0 ∧ ¬∀ c, c ≠ a → x c i = 0

lemma mem_own {a : A} {i : k} : i ∈ own x a ↔ x a i ≠ 0 ∧ ∀ c, c ≠ a → x c i = 0 := by simp [own]
lemma mem_common {a : A} {i : k} : i ∈ common x a ↔ x a i ≠ 0 ∧ ¬∀ c, c ≠ a → x c i = 0 := by simp [common]

/-- A shared feature carries at most `σ` times the prior variance of an own one, and `h` bounds the ratio of their numbers. -/
structure MostlyOwn (x : A → k → ℝ) (l0 : k → ℝ) (v b σ h : ℝ) : Prop where
  one_le : 1 ≤ σ
  strength : ∀ a, ∀ i ∈ own x a, ∀ j ∈ common x a, x a j ^ 2 / l0 j ≤ σ * (x a i ^ 2 / l0 i)
  count : ∀ a, (common x a).card * (σ * (1 + b / v)) ≤ h * (own x a).card

lemma split_sum (x : A → k → ℝ) (a : A) (F : k → ℝ) :
    ∑ i, F i * x a i ^ 2 = ∑ i ∈ own x a, F i * x a i ^ 2 + ∑ i ∈ common x a, F i * x a i ^ 2 := by
  have h : ∑ i, F i * x a i ^ 2 = ∑ i ∈ Finset.univ.filter (fun i => x a i ≠ 0), F i * x a i ^ 2 :=
    (Finset.sum_subset (Finset.filter_subset _ _) fun i _ hi => by
      have : x a i = 0 := by by_contra h; exact hi (Finset.mem_filter.2 ⟨Finset.mem_univ _, h⟩)
      rw [this]; ring).symm
  rw [h, ← Finset.sum_filter_add_sum_filter_not _ fun i => ∀ c, c ≠ a → x c i = 0, Finset.filter_filter, Finset.filter_filter]
  rfl

/-- If each common term is at most `C` times each own one, the common part is at most `h` times the own part. -/
lemma common_le {σ h C : ℝ} (hM : MostlyOwn x l0 v b σ h) (hC : 0 < C) (hCσ : C ≤ σ * (1 + b / v)) (a : A) {F : k → ℝ} (hF : ∀ i, 0 ≤ F i)
    (hle : ∀ i ∈ own x a, ∀ j ∈ common x a, F j * x a j ^ 2 ≤ C * (F i * x a i ^ 2)) :
    ∑ j ∈ common x a, F j * x a j ^ 2 ≤ h * ∑ i ∈ own x a, F i * x a i ^ 2 := by
  have hcount := hM.count a
  have hO : 0 ≤ ∑ i ∈ own x a, F i * x a i ^ 2 := Finset.sum_nonneg fun i _ => mul_nonneg (hF i) (sq_nonneg _)
  have hc0 : (0 : ℝ) ≤ (common x a).card := Nat.cast_nonneg _
  rcases (own x a).card.eq_zero_or_pos with h0 | h0
  · rw [h0, Nat.cast_zero, mul_zero] at hcount
    have : ((common x a).card : ℝ) = 0 := by nlinarith
    rw [Nat.cast_eq_zero, Finset.card_eq_zero] at this
    rw [Finset.card_eq_zero.1 h0, this]; simp
  · have hn : (0 : ℝ) < (own x a).card := Nat.cast_pos.2 h0
    have h1 : (own x a).card * ∑ j ∈ common x a, F j * x a j ^ 2 ≤ (common x a).card * (C * ∑ i ∈ own x a, F i * x a i ^ 2) := by
      calc _ = ∑ j ∈ common x a, ∑ i ∈ own x a, F j * x a j ^ 2 := by
            rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by rw [Finset.sum_const, nsmul_eq_mul]
        _ ≤ ∑ j ∈ common x a, ∑ i ∈ own x a, C * (F i * x a i ^ 2) :=
            Finset.sum_le_sum fun j hj => Finset.sum_le_sum fun i hi => hle i hi j hj
        _ = _ := by rw [Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum]
    refine le_of_mul_le_mul_left (h1.trans ?_) hn
    calc _ = (common x a).card * C * ∑ i ∈ own x a, F i * x a i ^ 2 := by ring
      _ ≤ h * (own x a).card * ∑ i ∈ own x a, F i * x a i ^ 2 :=
          mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_left hCσ hc0).trans hcount) hO
      _ = _ := by ring

lemma MostlyOwn.private {σ h : ℝ} (hM : MostlyOwn x l0 v b σ h) (hv : 0 < v) (hb : 0 ≤ b) (hl : ∀ i, 0 < l0 i) (hh : h ≤ 1) (a : A) :
    Private x l0 (1 / 2) a := by
  have hσ := hM.one_le
  have e : ∀ s : Finset k, ∑ i ∈ s, x a i ^ 2 / l0 i = ∑ i ∈ s, (l0 i)⁻¹ * x a i ^ 2 := fun s =>
    Finset.sum_congr rfl fun i _ => by rw [div_eq_inv_mul]
  have h1 := common_le hM (by linarith : 0 < σ) (le_mul_of_one_le_right (by linarith) (le_add_of_nonneg_right (by positivity))) a
    (F := fun i => (l0 i)⁻¹) (fun i => (inv_pos.2 (hl i)).le) fun i hi j hj => by
      have := hM.strength a i hi j hj
      simpa only [div_eq_inv_mul] using this
  have hO : 0 ≤ ∑ i ∈ own x a, (l0 i)⁻¹ * x a i ^ 2 := Finset.sum_nonneg fun i _ => mul_nonneg (inv_pos.2 (hl i)).le (sq_nonneg _)
  have h2 : ∑ i ∈ own x a, (l0 i)⁻¹ * x a i ^ 2 ≤ ∑ i ∈ Finset.univ.filter (fun i => ∀ b, b ≠ a → x b i = 0), (l0 i)⁻¹ * x a i ^ 2 :=
    Finset.sum_le_sum_of_subset_of_nonneg (fun i hi => Finset.mem_filter.2 ⟨Finset.mem_univ _, (Finset.mem_filter.1 hi).2.2⟩)
      fun i _ _ => mul_nonneg (inv_pos.2 (hl i)).le (sq_nonneg _)
  rw [Private, e, e, split_sum x a fun i => (l0 i)⁻¹]
  nlinarith

/-- The overlap a diagonal memory sees then stays below `|A| h²`, whatever is played and seen. -/
lemma MostlyOwn.overlap_le {σ h : ℝ} (hM : MostlyOwn x l0 v b σ h) (hv : 0 < v) (hb : 0 ≤ b) (hl : ∀ i, 0 < l0 i) (hh : 0 ≤ h)
    {z : Mem (Matrix k k ℝ × (k → ℝ)) k m} (hz : Tracked x l0 v b z) (hpos : ∀ a, 0 < var' x z.1 a) (a : A) :
    overlap x z.1 a ≤ Fintype.card A * h ^ 2 := by
  obtain ⟨p, w, hp, hp0, hw, -, hpw⟩ := hz
  have hσ := hM.one_le
  have hbv : 0 ≤ b / v := by positivity
  have e : ∀ a, var' x z.1 a = ∑ i, p i * x a i ^ 2 := fun a => by rw [var', hp, form_diag]
  -- the common part of every lossy variance
  have key : ∀ a, ∑ j ∈ common x a, p j * x a j ^ 2 ≤ h * var' x z.1 a := fun a => by
    have h1 := common_le hM (by positivity : 0 < σ * (1 + b / v)) le_rfl a (F := p) (fun i => (hp0 i).1.le) fun i hi j hj => by
      have hi' := (Finset.mem_filter.1 hi).2
      set Ai := x a i ^ 2 / l0 i with hAi
      set Aj := x a j ^ 2 / l0 j with hAj
      have hli := hl i
      have hlj := hl j
      have hwa := hw a
      have hAi0 : 0 ≤ Ai := by positivity
      have hAj0 : 0 ≤ Aj := by positivity
      have hs : Aj ≤ σ * Ai := hM.strength a i hi j hj
      have low : Ai / (1 + w a * Ai) ≤ p i * x a i ^ 2 := by
        have e1 : ∑ c, w c * x c i ^ 2 = w a * x a i ^ 2 :=
          Finset.sum_eq_single a (fun c _ hc => by rw [hi'.2 c hc]; ring) fun h => absurd (Finset.mem_univ a) h
        have h3 := (hpw i).1
        rw [e1] at h3
        have h4 : (l0 i + w a * x a i ^ 2)⁻¹ ≤ p i := inv_le_of_inv_le₀ (hp0 i).1 h3
        have e2 : Ai / (1 + w a * Ai) = (l0 i + w a * x a i ^ 2)⁻¹ * x a i ^ 2 := by rw [hAi]; field_simp
        rw [e2]; exact mul_le_mul_of_nonneg_right h4 (sq_nonneg _)
      have high : p j * x a j ^ 2 ≤ (1 + b / v) * (Aj / (1 + w a * Aj)) := by
        have h1 : l0 j + w a * x a j ^ 2 ≤ l0 j + ∑ c, w c * x c j ^ 2 := add_le_add_right
          (Finset.single_le_sum (f := fun c => w c * x c j ^ 2) (fun c _ => mul_nonneg (hw c) (sq_nonneg _)) (Finset.mem_univ a)) _
        have h2 : v / (v + b) * (l0 j + w a * x a j ^ 2) ≤ (p j)⁻¹ := (mul_le_mul_of_nonneg_left h1 (by positivity)).trans (hpw j).2
        have h3 := inv_anti₀ (by positivity) h2
        rw [inv_inv] at h3
        have e2 : (1 + b / v) * (Aj / (1 + w a * Aj)) = (v / (v + b) * (l0 j + w a * x a j ^ 2))⁻¹ * x a j ^ 2 := by
          rw [hAj]; field_simp
        rw [e2]; exact mul_le_mul_of_nonneg_right h3 (sq_nonneg _)
      have mid : Aj / (1 + w a * Aj) ≤ σ * (Ai / (1 + w a * Ai)) := by
        rw [show σ * (Ai / (1 + w a * Ai)) = σ * Ai / (1 + w a * Ai) from (mul_div_assoc _ _ _).symm,
          div_le_div_iff₀ (by positivity) (by positivity)]
        have : w a * Ai * Aj ≤ σ * (w a * Ai * Aj) := le_mul_of_one_le_left (by positivity) hσ
        nlinarith
      calc p j * x a j ^ 2 ≤ (1 + b / v) * (Aj / (1 + w a * Aj)) := high
        _ ≤ (1 + b / v) * (σ * (Ai / (1 + w a * Ai))) := mul_le_mul_of_nonneg_left mid (by positivity)
        _ ≤ (1 + b / v) * (σ * (p i * x a i ^ 2)) := by gcongr
        _ = _ := by ring
    refine h1.trans (mul_le_mul_of_nonneg_left ?_ hh)
    rw [e, split_sum x a p]
    exact le_add_of_nonneg_right (Finset.sum_nonneg fun i _ => mul_nonneg (hp0 i).1.le (sq_nonneg _))
  have one : ∀ d ∈ Finset.univ.erase a, shared x z.1 d a ≤ h ^ 2 := fun d hd => by
    have hda := Finset.ne_of_mem_erase hd
    have h1 : ∑ i, z.1.1 i i * |x d i * x a i| = ∑ i ∈ common x d ∩ common x a, √(p i * x d i ^ 2) * √(p i * x a i ^ 2) := by
      rw [hp]; simp only [diagonal_apply_eq]
      refine (Finset.sum_subset (Finset.subset_univ (common x d ∩ common x a)) fun i _ hi => ?_).symm.trans
        (Finset.sum_congr rfl fun i _ => ?_)
      · by_cases h1 : x d i = 0
        · rw [h1]; simp
        by_cases h2 : x a i = 0
        · rw [h2]; simp
        exact absurd (Finset.mem_inter.2 ⟨Finset.mem_filter.2 ⟨Finset.mem_univ _, h1, fun h => h2 (h a hda.symm)⟩,
          Finset.mem_filter.2 ⟨Finset.mem_univ _, h2, fun h => h1 (h d hda)⟩⟩) hi
      · rw [← Real.sqrt_mul (mul_nonneg (hp0 i).1.le (sq_nonneg _)),
          show p i * x d i ^ 2 * (p i * x a i ^ 2) = (p i * (x d i * x a i)) ^ 2 by ring, Real.sqrt_sq_eq_abs, abs_mul (p i),
          abs_of_pos (hp0 i).1]
    have h2 := Finset.sum_mul_sq_le_sq_mul_sq (common x d ∩ common x a) (fun i => √(p i * x d i ^ 2)) fun i => √(p i * x a i ^ 2)
    have h3 : ∀ c, ∀ i ∈ common x d ∩ common x a, √(p i * x c i ^ 2) ^ 2 = p i * x c i ^ 2 := fun c i _ =>
      Real.sq_sqrt (mul_nonneg (hp0 i).1.le (sq_nonneg _))
    rw [Finset.sum_congr rfl (h3 d), Finset.sum_congr rfl (h3 a)] at h2
    have h4 : ∀ c, common x d ∩ common x a ⊆ common x c → ∑ i ∈ common x d ∩ common x a, p i * x c i ^ 2 ≤ h * var' x z.1 c := fun c hc =>
      (Finset.sum_le_sum_of_subset_of_nonneg hc fun i _ _ => mul_nonneg (hp0 i).1.le (sq_nonneg _)).trans (key c)
    rw [shared, h1, div_le_iff₀ (mul_pos (hpos d) (hpos a))]
    refine h2.trans ((mul_le_mul (h4 d Finset.inter_subset_left) (h4 a Finset.inter_subset_right)
      (Finset.sum_nonneg fun i _ => mul_nonneg (hp0 i).1.le (sq_nonneg _)) (mul_nonneg hh (hpos d).le)).trans (le_of_eq (by ring)))
  refine (Finset.sum_le_card_nsmul _ _ _ one).trans ?_
  rw [nsmul_eq_mul]
  exact mul_le_mul_of_nonneg_right (Nat.cast_le.2 (Finset.card_le_univ _)) (sq_nonneg _)

/-- The condition can be met: two behaviours with `n` features each, one more that both use, and prior variance equal to the noise.
The exponent of `mostly_own_rate` is below 1 from `n = 129` on. -/
def many (n : ℕ) (a : Fin 2) : Fin 2 × Fin n ⊕ Unit → ℝ := Sum.elim (fun i => if i.1 = a then 1 else 0) fun _ => 1

lemma many_own {n : ℕ} (hn : 129 ≤ n) : MostlyOwn (many n) (fun _ => (n : ℝ) + 1) 1 1 1 (2 / n) ∧
    (∀ a, ∑ i, many n a i ^ 2 / ((n : ℝ) + 1) ≤ 1) ∧
    8 * ((Fintype.card (Fin 2) : ℝ) * (2 / n) ^ 2) * Fintype.card (Fin 2 × Fin n ⊕ Unit) < 1 := by
  have hn' : (129 : ℝ) ≤ n := by exact_mod_cast hn
  have inl : ∀ a c (j : Fin n), many n a (Sum.inl (c, j)) = if c = a then 1 else 0 := fun _ _ _ => rfl
  have inr : ∀ a u, many n a (Sum.inr u) = 1 := fun _ _ => rfl
  have ho : ∀ a, own (many n) a = Finset.univ.image fun i : Fin n => Sum.inl (a, i) := fun a => by
    ext i
    rw [mem_own, Finset.mem_image]
    constructor
    · rintro ⟨h1, h2⟩
      rcases i with ⟨c, i⟩ | i
      · have : c = a := by by_contra hc; rw [inl, ite_eq_right hc] at h1; exact h1 rfl
        exact ⟨i, Finset.mem_univ _, by rw [this]⟩
      · exact absurd (h2 (a + 1) (by omega)) one_ne_zero
    · rintro ⟨j, -, rfl⟩
      exact ⟨by rw [inl, ite_eq_left rfl]; exact one_ne_zero, fun d hd => by rw [inl, ite_eq_right hd.symm]⟩
  have hc : ∀ a, common (many n) a ⊆ {Sum.inr ()} := fun a i hi => by
    obtain ⟨h1, h2⟩ := mem_common.1 hi
    rcases i with ⟨c, i⟩ | i
    · have hca : c = a := by by_contra hc; rw [inl, ite_eq_right hc] at h1; exact h1 rfl
      exact absurd (fun d hd => by rw [inl, hca, ite_eq_right (Ne.symm hd)]) h2
    · simp
  refine ⟨⟨le_rfl, fun a i hi j hj => ?_, fun a => ?_⟩, fun a => ?_, ?_⟩
  · rw [Finset.mem_singleton.1 (hc a hj)]
    rw [ho] at hi
    obtain ⟨i, -, rfl⟩ := Finset.mem_image.1 hi
    rw [inl, inr, ite_eq_left rfl, one_mul]
  · have h1 : ((common (many n) a).card : ℝ) ≤ 1 := by exact_mod_cast (Finset.card_le_card (hc a)).trans (by simp)
    rw [ho, Finset.card_image_of_injective _ fun i j h => (Prod.mk.inj (Sum.inl.inj h)).2, Finset.card_univ, Fintype.card_fin, div_mul_cancel₀ _ (by positivity)]
    linarith
  · rw [← Finset.sum_div, Fintype.sum_sum_type, Fintype.sum_prod_type, div_le_one (by positivity)]
    simp [inl, inr]
  · simp only [Fintype.card_sum, Fintype.card_prod, Fintype.card_fin, Fintype.card_unit]
    push_cast
    have e : 8 * (2 * (2 / (n : ℝ)) ^ 2) * (2 * n + 1) = 64 * (2 * n + 1) / n ^ 2 := by field_simp; ring
    rw [e, div_lt_one (by positivity)]
    nlinarith

/-- **Mostly own features are enough.** The same loss as `overlap_loss`, now with conditions on the features and the prior only. -/
theorem mostly_own_loss {σ h : ℝ} (hM : MostlyOwn x l0 v b σ h) (hh : 0 < h) (hAh : Fintype.card A * h ^ 2 ≤ 1 / 4)
    (hv : 0 < v) (hl : ∀ i, 0 < l0 i) (hb : ∀ a, ∑ i, x a i ^ 2 / l0 i ≤ b) (hq : 1 ≤ q)
    (hs : ∀ a, ((Finset.univ.filter fun i => x a i ≠ 0).card : ℝ) ≤ q) (hne : ∀ a, x a ≠ 0) (hX : ∀ a i, x a i ^ 2 ≤ X)
    {L : ℝ} (hL : ∀ a, x a ⬝ᵥ x a ≤ L) (ht : 0 < t) (hg : IsGreedy (fun _ z => index' x t z.1) g)
    {z0 : Mem (Matrix k k ℝ × (k → ℝ)) k m} (hP0 : z0.2.1.1 = diagonal fun i => (l0 i)⁻¹)
    (h0 : z0.1 = (z0.2.1.1, fun i => z0.2.2 i j0)) (N : ℕ) (π : Policy A (m → ℝ)) :
    let D := model (lossy diagPart diagPart_meas x j0 v hv)
    let β := q * (1 + b / v)
    let R' := reach v X N z0.2.1.1
    D.bayesReturn (fun y => y j0) 1 z0 N π - D.bayesReturn (fun y => y j0) 1 z0 N (D.play z0 N g hg.meas)
      ≤ N * (4 * (Real.log (Fintype.card A) + 1) / t) + (β + 1 / 4) * (t / 2) * (v + b) * room v L N z0.2.1.1
        + N * (4 * β / t) * (Real.exp (8 * (Fintype.card A * h ^ 2) * R') * (16 * Fintype.card A * R')) := by
  intro D β R'
  have a0 := Classical.arbitrary A
  have hb0 : 0 ≤ b := (Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hl i).le).trans (hb a0)
  have hA : (1 : ℝ) ≤ Fintype.card A := by exact_mod_cast Fintype.card_pos (α := A)
  have hh1 : h ≤ 1 := by nlinarith
  have hpriv := hM.private hv hb0 hl hh1
  have hJ : ∀ z : Mem (Matrix k k ℝ × (k → ℝ)) k m, (Tracked x l0 v b z ∧ ∀ a, var x z a ≤ b) →
      Loose x l0 v b (Fintype.card A * h ^ 2) z := fun z hz => by
    refine ⟨hz.1, hM.overlap_le hv hb0 hl hh.le hz.1 fun a => ?_, hz.2⟩
    refine (mul_pos one_half_pos ?_).trans_le ((diag_ratio hv hl hb0 hq hs hz.1 a).1 one_half_pos.le (hpriv a))
    have := z.2.1.2.dotProduct_mulVec_pos (hne a)
    rw [star_trivial] at this; exact this
  have hz0 : Tracked x l0 v b z0 ∧ ∀ a, var x z0 a ≤ b := by
    refine ⟨tracked_start hv hl hb0 hP0 (by rw [h0]), fun a => ?_⟩
    rw [var, hP0, form_diag]
    refine (le_of_eq (Finset.sum_congr rfl fun i _ => ?_)).trans (hb a)
    rw [div_eq_inv_mul]
  have H := overlap_loss hv hl hb hq hs hne hX hL one_half_pos (by norm_num) hpriv (by positivity) hAh ht hg hJ
    (fun n z y hz => ⟨tracked_step hv hl hb hz.1 _ y, fun a => (step_form_le hv z.2.1.2 (x a)).trans (hz.2 a)⟩) hz0 (by rw [h0]) N π
  have e : z0.1.1 = z0.2.1.1 := by rw [h0]
  rw [e] at H
  refine H.trans (le_of_eq ?_)
  change _ = N * (4 * (Real.log (Fintype.card A) + 1) / t) + (q * (1 + b / v) + 1 / 4) * (t / 2) * (v + b) * room v L N z0.2.1.1
    + N * (4 * (q * (1 + b / v)) / t) * (Real.exp (8 * (Fintype.card A * h ^ 2) * reach v X N z0.2.1.1)
      * (16 * Fintype.card A * reach v X N z0.2.1.1))
  have e1 : 2 * (Real.log (Fintype.card A) + 1) / (1 / 2 * t) = 4 * (Real.log (Fintype.card A) + 1) / t := by field_simp; ring
  have e2 : 2 * (q * (1 + b / v)) / (1 / 2 * t) = 4 * (q * (1 + b / v)) / t := by field_simp; ring
  rw [e1, e2]; ring

lemma room_le_log {L : ℝ} (hv : 0 < v) (hL : 0 ≤ L) {P : Matrix k k ℝ} (hP : P.PosDef) :
    ∃ C, 0 ≤ C ∧ ∀ N : ℕ, room v L N P ≤ C * (1 + Real.log (N + 1)) := by
  have ht := trace_inv_pos hP
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  set d := (Fintype.card k : ℝ)
  set T := (P⁻¹.trace + L / v) / d with hT
  have hT0 : 0 < T := by positivity
  refine ⟨|Real.log P.det| + d * |Real.log T| + d, by positivity, fun N => ?_⟩
  have hu : (0 : ℝ) < N + 1 := by positivity
  have hlog : 0 ≤ Real.log ((N : ℝ) + 1) := Real.log_nonneg (by linarith [(Nat.cast_nonneg N : (0 : ℝ) ≤ N)])
  have h1 : Real.log ((P⁻¹.trace + N * (L / v)) / d) ≤ Real.log T + Real.log (N + 1) := by
    rw [← Real.log_mul hT0.ne' hu.ne']
    refine Real.log_le_log (by positivity) ?_
    rw [hT, div_mul_eq_mul_div]
    refine div_le_div_of_nonneg_right ?_ hd.le
    have : 0 ≤ L / v := by positivity
    have : (0 : ℝ) ≤ N := Nat.cast_nonneg N
    nlinarith
  have h2 := mul_le_mul_of_nonneg_left h1 hd.le
  have h3 := le_abs_self (Real.log P.det)
  have h4 := mul_le_mul_of_nonneg_left (le_abs_self (Real.log T)) hd.le
  have h5 : 0 ≤ (|Real.log P.det| + d * |Real.log T|) * Real.log (N + 1) := by positivity
  unfold room; linarith

/-- **The rate.** Let `κ = 8 |A| h² d`, with `d` the number of features. With bonus weight `(N + 1) ^ ((1 + κ) / 2)` the loss of the
diagonal agent over `N` episodes is at most a constant times `N ^ ((1 + κ) / 2) log N`. It is sublinear when `κ < 1`, and tends to the
rate of the exact memory as the overlap goes to zero. -/
theorem mostly_own_rate {σ h : ℝ} (hM : MostlyOwn x l0 v b σ h) (hh : 0 < h) (hAh : Fintype.card A * h ^ 2 ≤ 1 / 4)
    (hv : 0 < v) (hl : ∀ i, 0 < l0 i) (hb : ∀ a, ∑ i, x a i ^ 2 / l0 i ≤ b) (hq : 1 ≤ q)
    (hs : ∀ a, ((Finset.univ.filter fun i => x a i ≠ 0).card : ℝ) ≤ q) (hne : ∀ a, x a ≠ 0)
    {z0 : Mem (Matrix k k ℝ × (k → ℝ)) k m} (hP0 : z0.2.1.1 = diagonal fun i => (l0 i)⁻¹)
    (h0 : z0.1 = (z0.2.1.1, fun i => z0.2.2 i j0)) :
    let D := model (lossy diagPart diagPart_meas x j0 v hv)
    let κ := 8 * (Fintype.card A * h ^ 2) * Fintype.card k
    ∃ C, ∀ (N : ℕ) (g : ℕ → Mem (Matrix k k ℝ × (k → ℝ)) k m → A)
      (hg : IsGreedy (fun _ z => index' x (((N : ℝ) + 1) ^ ((1 + κ) / 2)) z.1) g) (π : Policy A (m → ℝ)),
      D.bayesReturn (fun y => y j0) 1 z0 N π - D.bayesReturn (fun y => y j0) 1 z0 N (D.play z0 N g hg.meas)
        ≤ C * (((N : ℝ) + 1) ^ ((1 + κ) / 2) * (1 + Real.log (N + 1))) := by
  intro D κ
  have a0 := Classical.arbitrary A
  have hb0 : 0 ≤ b := (Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hl i).le).trans (hb a0)
  let X := ∑ a, ∑ i, x a i ^ 2
  have hX : ∀ a i, x a i ^ 2 ≤ X := fun a i => (Finset.single_le_sum (f := fun i => x a i ^ 2) (fun _ _ => sq_nonneg _)
    (Finset.mem_univ i)).trans (Finset.single_le_sum (f := fun a => ∑ i, x a i ^ 2)
      (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ a))
  have hX0 : 0 ≤ X := (sq_nonneg _).trans (hX a0 (Classical.arbitrary k))
  have hL : ∀ a, x a ⬝ᵥ x a ≤ X := fun a => by
    have e : x a ⬝ᵥ x a = ∑ i, x a i ^ 2 := Finset.sum_congr rfl fun i _ => (sq _).symm
    rw [e]
    exact Finset.single_le_sum (f := fun a => ∑ i, x a i ^ 2) (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ a)
  obtain ⟨C1, hC1, hroom⟩ := room_le_log hv hX0 z0.2.1.2
  let M := X / v * ∑ i, (l0 i)⁻¹
  have hM0 : 0 ≤ M := mul_nonneg (by positivity) (Finset.sum_nonneg fun i _ => (inv_pos.2 (hl i)).le)
  have hd : (0 : ℝ) ≤ Fintype.card k := Nat.cast_nonneg _
  set d := (Fintype.card k : ℝ) with hdd
  set ω := Fintype.card A * h ^ 2 with hω
  have hω0 : 0 ≤ ω := by positivity
  have hκ : 0 ≤ κ := by positivity
  set l := Real.log (Fintype.card A) + 1 with hll
  have hl0 : 0 ≤ l := by have := Real.log_natCast_nonneg (Fintype.card A); positivity
  set β := q * (1 + b / v) with hβ
  have hβ0 : 0 ≤ β := by positivity
  let C2 := d * (Real.log (1 + M) + 1)
  have hlM : 0 ≤ Real.log (1 + M) := Real.log_nonneg (by linarith)
  have hC2 : 0 ≤ C2 := by positivity
  refine ⟨4 * l + (β + 1 / 4) * (1 / 2) * (v + b) * C1
    + 4 * β * (Real.exp (κ * Real.log (1 + M)) * (16 * Fintype.card A * C2)), fun N g hg π => ?_⟩
  set u := (N : ℝ) + 1 with hu
  have hN : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have hu1 : 1 ≤ u := by linarith
  have hu0 : 0 < u := by linarith
  have hlg : 0 ≤ Real.log u := Real.log_nonneg hu1
  set lg := 1 + Real.log u with hlgd
  have hlg1 : 1 ≤ lg := by linarith
  set t := u ^ ((1 + κ) / 2) with ht
  have ht0 : 0 < t := Real.rpow_pos_of_pos hu0 _
  have H := mostly_own_loss hM hh hAh hv hl hb hq hs hne hX hL ht0 hg hP0 h0 N π
  refine H.trans ?_
  change N * (4 * l / t) + (β + 1 / 4) * (t / 2) * (v + b) * room v X N z0.2.1.1
    + N * (4 * β / t) * (Real.exp (8 * ω * reach v X N z0.2.1.1) * (16 * Fintype.card A * reach v X N z0.2.1.1)) ≤ _
  have hreach : reach v X N z0.2.1.1 ≤ d * (Real.log (1 + M) + Real.log u) := by
    rw [reach, hP0]
    have : ∀ i ∈ Finset.univ, Real.log (1 + N * (X / v) * diagonal (fun i => (l0 i)⁻¹) i i) ≤ Real.log (1 + M) + Real.log u := fun i _ => by
      have hli := inv_pos.2 (hl i)
      rw [diagonal_apply_eq, ← Real.log_mul (by positivity) hu0.ne']
      refine Real.log_le_log (by positivity) ?_
      have h1 : X / v * (l0 i)⁻¹ ≤ M := mul_le_mul_of_nonneg_left
        (Finset.single_le_sum (f := fun i => (l0 i)⁻¹) (fun i _ => (inv_pos.2 (hl i)).le) (Finset.mem_univ i)) (by positivity)
      have h2 := mul_le_mul_of_nonneg_left h1 hN
      rw [hu]; nlinarith
    refine (Finset.sum_le_card_nsmul _ _ _ this).trans (le_of_eq ?_)
    rw [nsmul_eq_mul, Finset.card_univ]
  have hreach0 : 0 ≤ reach v X N z0.2.1.1 := reach_nonneg hv hX0 (fun i => by rw [hP0, diagonal_apply_eq]; exact inv_pos.2 (hl i)) N
  have hreach' : reach v X N z0.2.1.1 ≤ C2 * lg := hreach.trans (by
    have : 0 ≤ d * (Real.log (1 + M) * Real.log u) := by positivity
    simp only [C2, hlgd]; nlinarith)
  have hexp : Real.exp (8 * ω * reach v X N z0.2.1.1) ≤ Real.exp (κ * Real.log (1 + M)) * u ^ κ := by
    rw [Real.rpow_def_of_pos hu0, ← Real.exp_add]
    refine Real.exp_le_exp.2 ((mul_le_mul_of_nonneg_left hreach (by positivity)).trans (le_of_eq ?_))
    change _ = 8 * ω * d * _ + _ * (8 * ω * d); ring
  -- powers of the life
  have hNt : N / t * u ^ κ ≤ t := by
    rw [div_mul_eq_mul_div, div_le_iff₀ ht0]
    have e : t * t = u * u ^ κ := by
      rw [ht, ← Real.rpow_add hu0, ← Real.rpow_one_add' hu0.le (by positivity)]; congr 1; ring
    rw [e]; exact mul_le_mul_of_nonneg_right (by linarith) (Real.rpow_nonneg hu0.le _)
  have hNt' : N / t ≤ t := (le_mul_of_one_le_right (by positivity) (Real.one_le_rpow hu1 hκ)).trans hNt
  have p1 : N * (4 * l / t) ≤ 4 * l * (t * lg) := by
    have : N * (4 * l / t) = 4 * l * (N / t) := by ring
    rw [this]
    exact mul_le_mul_of_nonneg_left (hNt'.trans (le_mul_of_one_le_right ht0.le hlg1)) (by positivity)
  have p2 : (β + 1 / 4) * (t / 2) * (v + b) * room v X N z0.2.1.1 ≤ (β + 1 / 4) * (1 / 2) * (v + b) * C1 * (t * lg) :=
    (mul_le_mul_of_nonneg_left (hroom N) (by positivity)).trans (le_of_eq (by ring))
  have p3 : N * (4 * β / t) * (Real.exp (8 * ω * reach v X N z0.2.1.1) * (16 * Fintype.card A * reach v X N z0.2.1.1))
      ≤ 4 * β * (Real.exp (κ * Real.log (1 + M)) * (16 * Fintype.card A * C2)) * (t * lg) := by
    have h1 : Real.exp (8 * ω * reach v X N z0.2.1.1) * (16 * Fintype.card A * reach v X N z0.2.1.1)
        ≤ Real.exp (κ * Real.log (1 + M)) * u ^ κ * (16 * Fintype.card A * (C2 * lg)) :=
      mul_le_mul hexp (mul_le_mul_of_nonneg_left hreach' (by positivity)) (by positivity) (by positivity)
    refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans ?_
    have e : N * (4 * β / t) * (Real.exp (κ * Real.log (1 + M)) * u ^ κ * (16 * Fintype.card A * (C2 * lg)))
        = 4 * β * (Real.exp (κ * Real.log (1 + M)) * (16 * Fintype.card A * C2)) * (N / t * u ^ κ * lg) := by ring
    rw [e]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hNt (by linarith)) (by positivity)
  linarith

end Overlap

/-! ### Any lossy write: a finite price, and how fast it can grow -/

section Slip

variable {x : A → k → ℝ} {j0 : m} {v b t L : ℝ} {keep : Matrix k k ℝ → Matrix k k ℝ} {hkeep : Measurable keep}

/-- How far apart the best and the worst behaviour are, on average under the belief. No single episode costs more. -/
noncomputable def spread (x : A → k → ℝ) (j0 : m) (z : Mem S k m) : ℝ := best x j0 z + best (-x) j0 z

/-- The error of the lossy readout: twice the errors of the means, and `t` times those of the variances, capped by `spread`. -/
noncomputable def slip (x : A → k → ℝ) (j0 : m) (t : ℝ) (z : Mem (Matrix k k ℝ × (k → ℝ)) k m) : ℝ :=
  min (2 * ∑ a, |gap x j0 z a| + t * ∑ a, |var' x z.1 a - var x z a|) (spread x j0 z)

lemma loss_le_spread (z : Mem S k m) (a : A) : best x j0 z - paid x j0 z a ≤ spread x j0 z := by
  have h := paid_le_best (-x) j0 z a
  have e : paid (-x) j0 z a = -paid x j0 z a := neg_dotProduct _ _
  rw [e] at h; unfold spread; linarith

lemma spread_nonneg (z : Mem S k m) : 0 ≤ spread x j0 z := by
  have a := Classical.arbitrary A
  exact (sub_nonneg.2 (paid_le_best x j0 z a)).trans (loss_le_spread z a)

lemma belief_mean_meas {Θ S Z O A : Type*} [MeasurableSpace Θ] [MeasurableSpace S] [MeasurableSpace Z] [MeasurableSpace O]
    [MeasurableSpace A] {ν : Measure Θ} [SFinite ν] {μ : Measure O} (D : DensityModel ν μ S Z A) {f : Θ → ℝ} (hf : Measurable f) :
    Measurable fun z => ∫ θ, D.belief z θ * f θ ∂ν :=
  (D.belief_meas.mul (hf.comp measurable_snd)).stronglyMeasurable.integral_prod_right'.measurable

lemma best_meas (G : Setup S A k m) (x : A → k → ℝ) (j0 : m) : Measurable fun z : Mem S k m => best x j0 z :=
  belief_mean_meas (model G) (f := fun W => top x (W j0)) ((top_meas x).comp (measurable_pi_apply j0))

lemma slip_meas (x : A → k → ℝ) (j0 : m) (t : ℝ) : Measurable (slip x j0 t) := by
  have h1 : ∀ a, Measurable fun z : Mem (Matrix k k ℝ × (k → ℝ)) k m => |gap x j0 z a| := fun a =>
    continuous_abs.measurable.comp (gap_meas x j0 a)
  have h2 : ∀ a, Measurable fun z : Mem (Matrix k k ℝ × (k → ℝ)) k m => |var' x z.1 a - var x z a| := fun a =>
    continuous_abs.measurable.comp (((var'_meas x a).comp measurable_fst).sub (var_meas x a))
  let G : Setup (Matrix k k ℝ × (k → ℝ)) A k m := lossy id measurable_id x j0 1 one_pos
  exact (((Finset.measurable_sum _ fun a _ => h1 a).const_mul 2).add ((Finset.measurable_sum _ fun a _ => h2 a).const_mul t)).min
    ((best_meas G x j0).add (best_meas G (-x) j0))

lemma slip_nonneg (ht : 0 ≤ t) (z : Mem (Matrix k k ℝ × (k → ℝ)) k m) : 0 ≤ slip x j0 t z :=
  le_min (by positivity) (spread_nonneg z)

/-- The expected sum of a price at most `spread` is finite, and grows at most linearly. -/
lemma owed_le_spread {G : Setup S A k m} {g : ℕ → Mem S k m → A} {e : Mem S k m → ℝ} (he : Measurable e) (he0 : ∀ z, 0 ≤ e z)
    {c : ℝ} (hg : ∀ n, Measurable (g n)) (hle : ∀ z, e z ≤ spread x j0 z) (n : ℕ) (z : Mem S k m) :
    owed G g (fun _ z => c + e z) n z = n * c + owed G g (fun _ => e) n z ∧ owed G g (fun _ => e) n z ≤ n * spread x j0 z ∧
      Integrable (fun y => owed G g (fun _ => e) n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y) ∧
      Integrable fun y => owed G g (fun _ z => c + e z) n ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y := by
  have h1 := owed_le (G := G) (g := g) (e := fun _ => e) (Inv := fun _ => True) (E := fun n z => n * spread x j0 z) (fun _ => he)
    (fun _ z _ => he0 z) hg (fun _ _ _ _ => trivial) (fun z _ => by simp) fun n z _ => by
      have h2 := best_martingale x j0 G z (g (n + 1) z)
      have h3 := best_martingale (-x) j0 G z (g (n + 1) z)
      have e1 : ∀ y, n * spread x j0 ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y
          = n * (best x j0 ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y
            + best (-x) j0 ((model G).upd z (g (n + 1) z) y) * (model G).pred z (g (n + 1) z) y) := fun y => by unfold spread; ring
      simp only [e1]
      refine ⟨(h2.1.add h3.1).const_mul _, ?_⟩
      rw [integral_const_mul, integral_add h2.1 h3.1, h2.2, h3.2]
      have := hle z
      unfold spread at this ⊢
      push_cast; linarith
  have h2 : ∀ n z, owed G g (fun _ z => c + e z) n z = n * c + owed G g (fun _ => e) n z := by
    intro n
    induction n with
    | zero => intro z; simp [owed]
    | succ n ih =>
      intro z
      have hp := Belief.pred_integral (φ := G.φ z.1 (g (n + 1) z)) G.v_pos z.2.1.2 z.2.2
      have hp1 : Integrable ((model G).pred z (g (n + 1) z)) := hp.1
      have hp2 : ∫ y, (model G).pred z (g (n + 1) z) y = 1 := hp.2
      simp only [owed, ih, add_mul]
      rw [integral_add (hp1.const_mul _) (h1 n z trivial).2, integral_const_mul, hp2]
      push_cast; ring
  refine ⟨h2 n z, (h1 n z trivial).1, (h1 n z trivial).2, ?_⟩
  have hp1 : Integrable ((model G).pred z (g (n + 1) z)) :=
    (Belief.pred_integral (φ := G.φ z.1 (g (n + 1) z)) G.v_pos z.2.1.2 z.2.2).1
  simp only [h2, add_mul]
  exact (hp1.const_mul _).add (h1 n z trivial).2

/-- **Any lossy write.** Whatever `keep` throws away, the loss of the lossy index rule against any policy is that of the exact memory
plus the expected sum of the readout error along its own path. That sum is finite, and at most `N · spread`. -/
theorem lossy_loss (hv : 0 < v) (hL : ∀ a, x a ⬝ᵥ x a ≤ L) (ht : 0 < t) {g : ℕ → Mem (Matrix k k ℝ × (k → ℝ)) k m → A}
    (hg : IsGreedy (fun _ z => index' x t z.1) g) {z0 : Mem (Matrix k k ℝ × (k → ℝ)) k m} (hb : ∀ a, var x z0 a ≤ b) (N : ℕ)
    (π : Policy A (m → ℝ)) :
    let G := lossy keep hkeep x j0 v hv
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g hg.meas)
        ≤ N * ((Real.log (Fintype.card A) + 1) / t) + owed G g (fun _ => slip x j0 t) N z0
          + t / 2 * (v + b) * room v L N z0.2.1.1 ∧
      owed G g (fun _ => slip x j0 t) N z0 ≤ N * spread x j0 z0 := by
  intro G
  have a0 := Classical.arbitrary A
  have hb0 : 0 ≤ b := (var_nonneg x z0 a0).trans (hb a0)
  have hL0 : 0 ≤ L := (by simpa using dotProduct_star_self_nonneg (x a0) : 0 ≤ x a0 ⬝ᵥ x a0).trans (hL a0)
  have hlog : 0 ≤ Real.log (Fintype.card A) := Real.log_natCast_nonneg _
  have hB : ∀ l a i, |G.φ l a i| ≤ ∑ a, ∑ i, |x a i| :=
    fun l a i => (Finset.single_le_sum (f := fun i => |x a i|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)).trans
      (Finset.single_le_sum (f := fun a => ∑ i, |x a i|) (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (Finset.mem_univ a))
  have ho := owed_le_spread (G := G) (g := g) (c := (Real.log (Fintype.card A) + 1) / t) (slip_meas x j0 t) (slip_nonneg ht.le)
    hg.meas fun z => min_le_right _ _
  have h := owed_loss (j0 := j0) (G := G) (e := fun _ z => (Real.log (Fintype.card A) + 1) / t + slip x j0 t z)
    (lam := t / 2 * (v + b)) (Inv := fun z => ∀ a, var x z a ≤ b)
    (fun _ _ => rfl) hB (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) hL hL0 (by positivity) hg.meas
    (fun n z y hz a => (step_form_le hv z.2.1.2 (x a)).trans (hz a))
    (fun n z hz => by
      change _ ≤ _ + t / 2 * (v + b) * Real.log (1 + var x z (g n z) / v)
      have hsum : ∀ (F : A → ℝ) a, |F a| ≤ ∑ a, |F a| := fun F a =>
        Finset.single_le_sum (f := fun a => |F a|) (fun _ _ => abs_nonneg _) (Finset.mem_univ a)
      have h1 := lossy_priced (x := x) (j0 := j0) (z := z) (mean' := mean' x z.1) (var' := var' x z.1) (g := g n z) (α := 1) (β := 1)
        (e1 := ∑ a, |gap x j0 z a|) (e2 := ∑ a, |var' x z.1 a - var x z a|) (e3 := ∑ a, |var' x z.1 a - var x z a|)
        ht one_pos zero_le_one hv (hsum (gap x j0 z))
        (fun a => by have := (abs_le.1 (hsum (fun a => var' x z.1 a - var x z a) a)).1; linarith)
        (by have := (abs_le.1 (hsum (fun a => var' x z.1 a - var x z a) (g n z))).2; linarith) (hz _) (hg.le n z)
      rw [one_mul, one_mul] at h1
      have h2 := loss_le_spread (x := x) (j0 := j0) z (g n z)
      have h3 : 0 ≤ t / 2 * (v + b) * Real.log (1 + var x z (g n z) / v) := by
        have := var_nonneg x z (g n z)
        have : 0 ≤ Real.log (1 + var x z (g n z) / v) := Real.log_nonneg (le_add_of_nonneg_right (by positivity))
        positivity
      have h4 : 0 ≤ (Real.log (Fintype.card A) + 1) / t := by positivity
      rw [slip, ← min_add_add_left, ← min_add_add_right]
      exact le_min (by linarith) (by linarith))
    (fun n z _ => (ho n z).2.2.2) hb N π
  rw [(ho N z0).1] at h
  exact ⟨h, (ho N z0).2.1⟩

end Slip

/-! ### Overlapping behaviours: writes that lose in proportion to life -/

section Blind

variable {x x' : A → k → ℝ} {j0 : m} {G : Setup S A k m} {B L b : ℝ} {g : ℕ → Mem S k m → A} {J : Mem S k m → Prop}

/-- A rule that only ever plays behaviours whose features `x` and `x'` agree on earns at most the best of `x'`. -/
theorem value_le_restricted (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (hg : ∀ n, Measurable (g n)) (hJ : ∀ n z y, J z → J ((model G).upd z (g n z) y)) (hplay : ∀ n z, J z → x (g n z) = x' (g n z)) :
    ∀ n z, J z → (model G).memory.run (fun y => y j0) 1 g 0 (fun _ => 0) n z ≤ n * best x' j0 z := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  have hspec := fun n => Env.run_spec (hw.envelope hr) hr hg (m := 0) (f := fun _ => 0) measurable_const (by simp) n
  simp only [zero_add] at hspec
  intro n
  induction n with
  | zero => intro z _; simp [Env.run]
  | succ n ih =>
    intro z hz
    set a := g (n + 1) z with ha
    have h1 := pred_mean (φ := G.φ z.1 a) G.v_pos z.2.1.2 z.2.2 j0
    have h2 := best_martingale x' j0 G z a
    have e : (model G).memory.run (fun y => y j0) 1 g 0 (fun _ => 0) (n + 1) z =
        (model G).look (fun y => y j0) 1 ((model G).memory.run (fun y => y j0) 1 g 0 (fun _ => 0) n) z a := by
      rw [← DensityModel.look_eq]; simp only [Env.run, zero_add, ← ha]
    rw [e]
    have hp : (G.φ z.1 a ⬝ᵥ fun i => z.2.2 i j0) = paid x' j0 z a := by rw [hx, hplay (n + 1) z hz]; rfl
    rw [hp] at h1
    calc _ ≤ ∫ y : m → ℝ, (y j0 * (model G).pred z a y + n * (best x' j0 ((model G).upd z a y) * (model G).pred z a y)) := by
          refine integral_mono (look_integrable hw (hspec n).1 (fun z => abs_le_of_env (hw.nonneg n z) ((hspec n).2 z)) z a)
            (h1.1.add (h2.1.const_mul _)) fun y => ?_
          have h3 := mul_le_mul_of_nonneg_right (ih _ (hJ (n + 1) z y hz)) ((model G).pred_nonneg z a y)
          rw [← ha] at h3
          simp only [NNReal.coe_one, one_mul]
          linarith
      _ = paid x' j0 z a + n * best x' j0 z := by
          have h4 := integral_add h1.1 (h2.1.const_mul (n : ℝ))
          refine h4.trans ?_
          rw [integral_const_mul, h2.2, h1.2]
      _ ≤ _ := by push_cast; linarith [paid_le_best x' j0 z a]

/-- What the agent gives up per episode is positive as soon as the behaviour it never tries might be the best one. -/
lemma best_lt (z : Mem S k m) (hsub : ∀ a, ∃ a', x' a = x a') (a0 : A) (w0 : k → ℝ) (hw0 : ∀ a, x' a ⬝ᵥ w0 < x a0 ⬝ᵥ w0) :
    best x' j0 z < best x j0 z := by
  have hP := z.2.1.2
  have h1 := top_integrable x hP fun i => z.2.2 i j0
  have h2 := top_integrable x' hP fun i => z.2.2 i j0
  have hle : ∀ w, top x' w ≤ top x w := fun w => ciSup_le fun a => by obtain ⟨a', h⟩ := hsub a; rw [h]; exact le_top x w a'
  rw [best_eq, best_eq, ← sub_pos, ← integral_sub h1 h2]
  have hdens : ∀ w, 0 < Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w := fun w => by
    have := hP.det_pos
    unfold Belief.normalVec; positivity
  refine (integral_pos_iff_support_of_nonneg (fun w => ?_) (h1.sub h2)).2 ?_
  · exact sub_nonneg.2 (mul_le_mul_of_nonneg_left (hle w) (hdens w).le)
  · let U : Set (k → ℝ) := ⋂ a, {w | x' a ⬝ᵥ w < x a0 ⬝ᵥ w}
    have hU : IsOpen U := isOpen_iInter_of_finite fun a => isOpen_lt (by fun_prop) (by fun_prop)
    refine (hU.measure_pos volume ⟨w0, Set.mem_iInter.2 hw0⟩).trans_le (measure_mono fun w hw => ?_)
    obtain ⟨a, ha⟩ := exists_eq_ciSup_of_finite (f := fun a => x' a ⬝ᵥ w)
    have h3 : top x' w < top x w := by
      rw [top, ← ha]; exact (Set.mem_iInter.1 hw a).trans_le (le_top x w a0)
    exact (sub_pos.2 (mul_lt_mul_of_pos_left h3 (hdens w))).ne'

/-- **The price of never trying.** Compared with the Bayes optimum, a rule that never plays outside `x'` loses the whole gap in every
episode, up to what the optimum itself must spend on learning, for any `s > 0`. -/
theorem blind_loss (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hL : ∀ a, x a ⬝ᵥ x a ≤ L)
    (hL0 : 0 ≤ L) (hg : ∀ n, Measurable (g n)) (hJ : ∀ n z y, J z → J ((model G).upd z (g n z) y))
    (hplay : ∀ n z, J z → x (g n z) = x' (g n z)) {z0 : Mem S k m} (h0 : J z0) (hb : ∀ a, var x z0 a ≤ b) {s : ℝ} (hs : 0 < s)
    (N : ℕ) :
    N * (best x j0 z0 - best x' j0 z0) - (N * ((Real.log (Fintype.card A) + 1) / s) + s / 2 * (G.v + b) * room G.v L N z0.2.1.1)
      ≤ (model G).V (fun y => y j0) 1 N z0 - (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g hg) := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  have hv := G.v_pos
  have hb0 : 0 ≤ b := (var_nonneg x z0 (Classical.arbitrary A)).trans (hb _)
  have hret : ∀ {g : ℕ → Mem S k m → A} (hg : ∀ n, Measurable (g n)),
      (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g hg) = _ := fun hg =>
    (DensityModel.bayesReturn_eq one_pos hr hw z0 N _).trans
      (Env.ret_play_eq (x0 := z0) (N := N) (hw.envelope hr) one_pos hr (fun _ _ => ENNReal.ofReal_ne_top) hg)
  have h1 := value_le_restricted (j0 := j0) hx hB hB0 hg hJ hplay N z0 h0
  obtain ⟨g', hg'⟩ := exists_greedy (Q := fun (_ : ℕ) (z : Mem S k m) a => index x j0 s z a) fun _ a => by
    have hP : Measurable fun z : Mem S k m => z.2.1.1 := measurable_subtypeVal.comp measurable_snd.fst
    exact (meas_dot measurable_const (Measurable.of_eval fun i => meas_entry measurable_snd.snd i j0)).add
      ((meas_dot measurable_const (meas_mulVec hP measurable_const)).const_mul _)
  have hlog : 0 ≤ Real.log (Fintype.card A) := Real.log_natCast_nonneg _
  have hInv : ∀ n (z : Mem S k m) y, (∀ a, var x z a ≤ b) → ∀ a, var x ((model G).upd z (g' n z) y) a ≤ b := fun n z y hz a =>
    (step_form_le hv z.2.1.2 (x a)).trans (hz a)
  have hs' := owed_drift (G := G) (g := g') (Ψ := fun _ => 0) (η := 0) (C := 0) (c := (Real.log (Fintype.card A) + 1) / s) hL hL0 hx
    (by positivity) le_rfl le_rfl hg'.meas measurable_const (fun _ => le_rfl) hInv (fun n z _ => by simp)
  have h2 := owed_value (j0 := j0) hx hB hB0 hL hL0 (by positivity : 0 ≤ s / 2 * (G.v + b)) hg'.meas hInv
    (fun n z hz => by rw [zero_mul, add_zero]; exact index_priced hs z hz hv (hg'.le n z)) (fun n z hz => (hs' n z hz).2) N z0 hb
  have h2' := (hs' N z0 hb).1
  have h3 := (bayes_optimal G hB hB0 zero_le_one hr coord_growth one_pos z0 N).1.2 ⟨(model G).play z0 N g' hg'.meas, rfl⟩
  change (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g' hg'.meas) ≤ _ at h3
  rw [hret hg'.meas] at h3
  rw [hret hg]
  simp only [mul_zero, zero_mul, add_zero] at h2 h2'
  linarith

/-- The room grows more slowly than any multiple of life. -/
lemma room_sublinear {v L : ℝ} (hv : 0 < v) (hL : 0 ≤ L) {P : Matrix k k ℝ} (hP : P.PosDef) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ N : ℕ in Filter.atTop, room v L N P ≤ ε * N := by
  have ht := trace_inv_pos hP
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  set d := (Fintype.card k : ℝ)
  set T := (P⁻¹.trace + L / v) / d with hT
  have hT0 : 0 < T := by positivity
  have h1 : ∀ᶠ N : ℕ in Filter.atTop, |Real.log N| ≤ ε / (2 * d) * |(N : ℝ)| := by
    have := (Real.isLittleO_log_id_atTop.comp_tendsto tendsto_natCast_atTop_atTop).def (by positivity : 0 < ε / (2 * d))
    simpa only [Function.comp_apply, id, Real.norm_eq_abs] using this
  have h2 : ∀ᶠ N : ℕ in Filter.atTop, (Real.log P.det + d * Real.log T) / (ε / 2) ≤ N :=
    tendsto_natCast_atTop_atTop.eventually_ge_atTop _
  filter_upwards [h1, h2, Filter.eventually_ge_atTop 1] with N h1 h2 h3
  have hN : (1 : ℝ) ≤ N := by exact_mod_cast h3
  have hN0 : (0 : ℝ) < N := by linarith
  rw [div_le_iff₀ (by positivity)] at h2
  have h4 : Real.log ((P⁻¹.trace + N * (L / v)) / d) ≤ Real.log T + Real.log N := by
    rw [← Real.log_mul hT0.ne' hN0.ne']
    refine Real.log_le_log (by positivity) ?_
    rw [hT, div_mul_eq_mul_div]
    refine div_le_div_of_nonneg_right ?_ hd.le
    nlinarith
  have h5 := (le_abs_self _).trans h1
  rw [abs_of_pos hN0] at h5
  have h6 := mul_le_mul_of_nonneg_left (h4.trans (add_le_add_right h5 _)) hd.le
  have e : d * (Real.log T + ε / (2 * d) * N) = d * Real.log T + ε / 2 * N := by field_simp
  rw [e] at h6
  unfold room; linarith

/-- So every such rule loses in proportion to its life, from the same length of life on. -/
theorem blind_linear (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hL : ∀ a, x a ⬝ᵥ x a ≤ L)
    (hL0 : 0 ≤ L) {z0 : Mem S k m} (h0 : J z0) {κ : ℝ} (hκ : κ < best x j0 z0 - best x' j0 z0) :
    ∀ᶠ N : ℕ in Filter.atTop, ∀ (g : ℕ → Mem S k m → A) (hg : ∀ n, Measurable (g n)),
      (∀ n z y, J z → J ((model G).upd z (g n z) y)) → (∀ n z, J z → x (g n z) = x' (g n z)) →
      κ * N ≤ (model G).V (fun y => y j0) 1 N z0 - (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g hg) := by
  set Δ := best x j0 z0 - best x' j0 z0 - κ with hΔ
  have hΔ0 : 0 < Δ := sub_pos.2 hκ
  have hv := G.v_pos
  let b := ∑ a, var x z0 a
  have hb : ∀ a, var x z0 a ≤ b := fun a => Finset.single_le_sum (fun a _ => var_nonneg x z0 a) (Finset.mem_univ a)
  have hb0 : 0 ≤ b := Finset.sum_nonneg fun a _ => var_nonneg x z0 a
  have hlog : 0 ≤ Real.log (Fintype.card A) := Real.log_natCast_nonneg _
  set l := Real.log (Fintype.card A) + 1 with hl
  have hl0 : 0 < l := by positivity
  let s := 2 * l / Δ
  have hs : 0 < s := by positivity
  filter_upwards [room_sublinear hv hL0 z0.2.1.2 (by positivity : 0 < Δ / 2 / (s / 2 * (G.v + b)))] with N hN g hg hJ hplay
  have h1 := blind_loss (j0 := j0) hx hB hB0 hL hL0 hg hJ hplay h0 hb hs N
  have h2 := mul_le_mul_of_nonneg_left hN (by positivity : 0 ≤ s / 2 * (G.v + b))
  have e1 : s / 2 * (G.v + b) * (Δ / 2 / (s / 2 * (G.v + b)) * N) = Δ / 2 * N := by field_simp
  have e2 : (N : ℝ) * (l / s) = Δ / 2 * N := by simp only [s]; field_simp
  rw [e1] at h2
  rw [e2] at h1
  have e3 : N * (best x j0 z0 - best x' j0 z0) = κ * N + Δ * N := by rw [hΔ]; ring
  linarith

/-! Two features and three behaviours: both features up, both down, and one against the other. The first two are played as long as
the third looks slightly worse. They say nothing about it, but they do write to both features. -/

def three : Fin 3 → Fin 2 → ℝ := ![![1, 1], ![-1, -1], ![1, -1]]
def tried : Fin 3 → Fin 2 → ℝ := ![![1, 1], ![-1, -1], ![1, 1]]

lemma tried_gap (z : Mem S (Fin 2) m) : best tried j0 z < best three j0 z := by
  refine best_lt z (fun a => ?_) 2 ![1, -1] fun a => ?_
  · fin_cases a
    · exact ⟨0, rfl⟩
    · exact ⟨1, rfl⟩
    · exact ⟨0, rfl⟩
  · fin_cases a <;> norm_num [tried, three, dotProduct, Fin.sum_univ_two]

variable {v δ : ℝ} {keep : Matrix (Fin 2) (Fin 2) ℝ → Matrix (Fin 2) (Fin 2) ℝ} {hkeep : Measurable keep}

/-- **Linear loss from a lossy write.** `K` holds of the coverage the agent keeps, whatever it plays among the first two. Under `K` the
first two behaviours look equally uncertain, and the third no more uncertain than they do. The third looks worse by `δ` to start with. Then
the agent never plays it, for any weights `t n ≥ 0` on the bonus and any ties, and its loss grows linearly. -/
theorem lossy_blind (K : Matrix (Fin 2) (Fin 2) ℝ → Prop) (hv : 0 < v) (hδ : 0 < δ)
    (hK : ∀ P, K P → ∃ p q, |q| ≤ p ∧ 0 ≤ q ∧ P = !![p, q; q, p]) (hstep : ∀ P, K P → ∀ a, a ≠ 2 → K (keep (Belief.stepP v (three a) P)))
    {z0 : Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m} (h0 : K z0.1.1) (hs : three 2 ⬝ᵥ z0.1.2 = -δ) {κ : ℝ}
    (hκ : κ < best three j0 z0 - best tried j0 z0) :
    let D := model (lossy keep hkeep three j0 v hv)
    ∀ᶠ N : ℕ in Filter.atTop, ∀ (t : ℕ → ℝ) (_ : ∀ n, 0 ≤ t n) (g : ℕ → Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m → Fin 3)
      (hg : IsGreedy (fun n z => index' three (t n) z.1) g),
      κ * N ≤ D.V (fun y => y j0) 1 N z0 - D.bayesReturn (fun y => y j0) 1 z0 N (D.play z0 N g hg.meas) := by
  intro D
  have hB : ∀ (l : Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) a i, |(lossy keep hkeep three j0 v hv).φ l a i| ≤ 1 := fun l a i => by
    change |three a i| ≤ 1
    fin_cases a <;> fin_cases i <;> norm_num [three]
  have hL : ∀ a, three a ⬝ᵥ three a ≤ 2 := fun a => by fin_cases a <;> norm_num [three, dotProduct, Fin.sum_univ_two]
  let J : Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m → Prop := fun z => K z.1.1 ∧ three 2 ⬝ᵥ z.1.2 = -δ
  filter_upwards [blind_linear (G := lossy keep hkeep three j0 v hv) (x' := tried) (J := J) (j0 := j0) (fun _ _ => rfl) hB zero_le_one hL
    zero_le_two ⟨h0, hs⟩ hκ] with N hN t ht g hg
  have hne : ∀ n z, J z → g n z ≠ 2 := fun n z hz h => by
    obtain ⟨p, q, hp, hq, hP⟩ := hK _ hz.1
    have e0 := hg.le n z 0
    have e1 := hg.le n z 1
    have h2 := hz.2
    have h3 := mul_nonneg (ht n) hq
    rw [h] at e0 e1
    simp only [index', mean', var', hP] at e0 e1
    simp [three, dotProduct, Fin.sum_univ_two, mulVec] at e0 e1 h2
    linarith
  refine hN g hg.meas (fun n z y hz => ⟨hstep _ hz.1 _ (hne n z hz), ?_⟩) fun n z hz => ?_
  · obtain ⟨p, q, _, _, hP⟩ := hK _ hz.1
    have h2 := hz.2
    have h3 : three 2 ⬝ᵥ Belief.gain v z.1.1 (three (g n z)) = 0 := by
      rw [Belief.gain, dotProduct_smul, hP]
      have := hne n z hz
      generalize g n z = a at this ⊢
      fin_cases a
      · simp [three, dotProduct, Fin.sum_univ_two, mulVec]; right; ring
      · simp [three, dotProduct, Fin.sum_univ_two, mulVec]; right; ring
      · exact absurd rfl this
    change three 2 ⬝ᵥ (z.1.2 + _ • Belief.gain v z.1.1 (three (g n z))) = -δ
    rw [dotProduct_add, dotProduct_smul, h3, smul_zero, add_zero, h2]
  · have := hne n z hz
    generalize g n z = a at this ⊢
    fin_cases a
    · rfl
    · rfl
    · exact absurd rfl this

/-- One exact step on `!![p, q; q, p]` along either of the first two behaviours takes the same amount off all four entries. -/
lemma blind_step (P : Matrix (Fin 2) (Fin 2) ℝ) {p q : ℝ} (hv : 0 < v) (hp : 0 ≤ p + q) (hP : P = !![p, q; q, p]) {a : Fin 3} (ha : a ≠ 2) :
    Belief.stepP v (three a) P = !![p - (p + q) ^ 2 / (v + 2 * (p + q)), q - (p + q) ^ 2 / (v + 2 * (p + q));
      q - (p + q) ^ 2 / (v + 2 * (p + q)), p - (p + q) ^ 2 / (v + 2 * (p + q))] := by
  have h : v + 2 * (p + q) ≠ 0 := by positivity
  have hs : Belief.spread v P (three a) = v + 2 * (p + q) := by
    subst hP
    fin_cases a
    · simp [Belief.spread, three, dotProduct, Fin.sum_univ_two, mulVec]; ring
    · simp [Belief.spread, three, dotProduct, Fin.sum_univ_two, mulVec]; ring
    · exact absurd rfl ha
  ext i j
  rw [Belief.stepP, Belief.kda, Belief.gain, hs]
  subst hP
  fin_cases a
  · fin_cases i <;> fin_cases j <;>
      simp [three, Fin.sum_univ_two, Matrix.mul_apply, Matrix.one_apply] <;> field_simp <;> ring
  · fin_cases i <;> fin_cases j <;>
      simp [three, Fin.sum_univ_two, Matrix.mul_apply, Matrix.one_apply] <;> field_simp <;> ring
  · exact absurd rfl ha

/-- **The diagonal write loses linearly.** Exact prior `p0 I`, exact start, one variance kept per feature, any bonus weights. The third
behaviour starts out a little worse, `δ > 0`. Every play of the first two shrinks its bonus too, though nothing was learned about it. -/
theorem diagonal_loses_linearly {p0 : ℝ} (hv : 0 < v) (hp0 : 0 < p0) (hδ : 0 < δ)
    {z0 : Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m} (hP : z0.2.1.1 = diagonal fun _ => p0)
    (h0 : z0.1 = (z0.2.1.1, fun i => z0.2.2 i j0)) (hs : paid three j0 z0 2 = -δ) :
    let D := model (lossy diagPart diagPart_meas three j0 v hv)
    ∃ κ > 0, ∀ᶠ N : ℕ in Filter.atTop, ∀ (t : ℕ → ℝ) (_ : ∀ n, 0 ≤ t n)
      (g : ℕ → Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m → Fin 3) (hg : IsGreedy (fun n z => index' three (t n) z.1) g),
      κ * N ≤ D.V (fun y => y j0) 1 N z0 - D.bayesReturn (fun y => y j0) 1 z0 N (D.play z0 N g hg.meas) := by
  refine ⟨(best three j0 z0 - best tried j0 z0) / 2, half_pos (sub_pos.2 (tried_gap z0)), ?_⟩
  refine lossy_blind (fun P => ∃ p, 0 < p ∧ P = !![p, 0; 0, p]) hv hδ (fun P ⟨p, hp, h⟩ => ⟨p, 0, by simpa using hp.le, le_rfl, h⟩)
    (fun P ⟨p, hp, h⟩ a ha => ⟨p - p ^ 2 / (v + 2 * p), ?_, ?_⟩) ⟨p0, hp0, ?_⟩ ?_ (half_lt_self (sub_pos.2 (tried_gap z0)))
  · rw [sub_pos, div_lt_iff₀ (by positivity)]; nlinarith [mul_pos hv hp]
  · rw [blind_step P hv (by linarith) h ha]
    ext i j; fin_cases i <;> fin_cases j <;> simp [diagPart]
  · rw [h0, hP]; ext i j; fin_cases i <;> fin_cases j <;> simp
  · rw [h0]; exact hs

/-- **A low-rank memory loses linearly when a behaviour lies outside its range.** The coverage kept is `c` times the first behaviour's
own direction, and `keep` may be anything that leaves such matrices alone, for instance truncation to rank one. -/
theorem low_rank_loses_linearly (hv : 0 < v) (hδ : 0 < δ) (hfix : ∀ c, 0 ≤ c → keep !![c, c; c, c] = !![c, c; c, c]) {c : ℝ} (hc : 0 ≤ c)
    {z0 : Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m}
    (h0 : z0.1 = (!![c, c; c, c], fun i => z0.2.2 i j0)) (hs : paid three j0 z0 2 = -δ) :
    let D := model (lossy keep hkeep three j0 v hv)
    ∃ κ > 0, ∀ᶠ N : ℕ in Filter.atTop, ∀ (t : ℕ → ℝ) (_ : ∀ n, 0 ≤ t n)
      (g : ℕ → Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m → Fin 3) (hg : IsGreedy (fun n z => index' three (t n) z.1) g),
      κ * N ≤ D.V (fun y => y j0) 1 N z0 - D.bayesReturn (fun y => y j0) 1 z0 N (D.play z0 N g hg.meas) := by
  refine ⟨(best three j0 z0 - best tried j0 z0) / 2, half_pos (sub_pos.2 (tried_gap z0)), ?_⟩
  refine lossy_blind (fun P => ∃ c, 0 ≤ c ∧ P = !![c, c; c, c]) hv hδ (fun P ⟨c, hc, h⟩ => ⟨c, c, by rw [abs_of_nonneg hc], hc, h⟩)
    (fun P ⟨c, hc, h⟩ a ha => ⟨c - (c + c) ^ 2 / (v + 2 * (c + c)), ?_, ?_⟩) ⟨c, hc, by rw [h0]⟩ (by rw [h0]; exact hs)
    (half_lt_self (sub_pos.2 (tried_gap z0)))
  · rw [sub_nonneg, div_le_iff₀ (by positivity)]; nlinarith [mul_nonneg hv.le hc]
  · rw [blind_step P hv (by linarith) h ha, hfix]
    rw [sub_nonneg, div_le_iff₀ (by positivity)]; nlinarith [mul_nonneg hv.le hc]

/-- **The readout error can grow in proportion to life, and never faster.** In the world of `diagonal_loses_linearly`, for every bonus
weight `t` above some `T`, the expected sum of the readout error along the agent's own path is at least `κ N` in the end. By
`lossy_loss` it is at most `N` times `spread`. So no bound of lower order holds for the diagonal write without a condition on the
overlap. -/
theorem slip_grows_linearly {p0 : ℝ} (hv : 0 < v) (hp0 : 0 < p0) (hδ : 0 < δ)
    {z0 : Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m} (hP : z0.2.1.1 = diagonal fun _ => p0)
    (h0 : z0.1 = (z0.2.1.1, fun i => z0.2.2 i j0)) (hs : paid three j0 z0 2 = -δ) :
    let G := lossy (m := m) diagPart diagPart_meas three j0 v hv
    ∃ κ > 0, ∃ T > 0, ∀ t ≥ T, ∀ᶠ N : ℕ in Filter.atTop, ∀ (g : ℕ → Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m → Fin 3)
      (_ : IsGreedy (fun _ z => index' three t z.1) g),
      κ * N ≤ owed G g (fun _ => slip three j0 t) N z0 ∧ owed G g (fun _ => slip three j0 t) N z0 ≤ N * spread three j0 z0 := by
  intro G
  obtain ⟨κ, hκ, h⟩ := diagonal_loses_linearly (j0 := j0) hv hp0 hδ hP h0 hs
  set l := Real.log (Fintype.card (Fin 3)) + 1 with hl
  have hl0 : 0 < l := by have := Real.log_natCast_nonneg (Fintype.card (Fin 3)); positivity
  refine ⟨κ / 2, half_pos hκ, 4 * l / κ, by positivity, fun t ht => ?_⟩
  have ht0 : 0 < t := lt_of_lt_of_le (by positivity) ht
  have hL : ∀ a, three a ⬝ᵥ three a ≤ 2 := fun a => by fin_cases a <;> norm_num [three, dotProduct, Fin.sum_univ_two]
  let b := ∑ a, var three z0 a
  have hb : ∀ a, var three z0 a ≤ b := fun a => Finset.single_le_sum (fun a _ => var_nonneg three z0 a) (Finset.mem_univ a)
  have hb0 : 0 ≤ b := Finset.sum_nonneg fun a _ => var_nonneg three z0 a
  filter_upwards [h, room_sublinear hv zero_le_two z0.2.1.2 (by positivity : 0 < κ / 4 / (t / 2 * (v + b)))] with N h1 h2 g hg
  have h3 := h1 (fun _ => t) (fun _ => ht0.le) g hg
  have hB : ∀ (s : Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) a i, |G.φ s a i| ≤ 1 := fun s a i => by
    change |three a i| ≤ 1
    fin_cases a <;> fin_cases i <;> norm_num [three]
  obtain ⟨π, hπ⟩ := (bayes_optimal G hB zero_le_one zero_le_one (measurable_pi_apply j0) coord_growth one_pos z0 N).1.1
  have h4 := lossy_loss (keep := diagPart) (hkeep := diagPart_meas) (j0 := j0) hv hL ht0 hg hb N π
  refine ⟨?_, h4.2⟩
  have h5 := h4.1
  have e1 : t / 2 * (v + b) * (κ / 4 / (t / 2 * (v + b)) * N) = κ / 4 * N := by field_simp
  have h6 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ t / 2 * (v + b))
  rw [e1] at h6
  have h7 : l / t ≤ κ / 4 := by
    rw [ge_iff_le, div_le_iff₀ hκ] at ht
    rw [div_le_iff₀ ht0]; linarith
  have h8 := mul_le_mul_of_nonneg_left h7 (Nat.cast_nonneg N : (0 : ℝ) ≤ N)
  change (model G).bayesReturn (fun y => y j0) 1 z0 N π = _ at hπ
  rw [hπ] at h5
  linarith

/-! ### No constant price

A prior that already ties two features together, and two behaviours. The agent keeps the diagonal and plays the first behaviour
again. Its own reading of the other feature never moves, the exact one follows the outcome, and outcomes have no bound. -/

def pair : Fin 2 → Fin 2 → ℝ := ![![0, 1], ![-1, 1]]

/-- **A lossy memory has no constant price.** The pointwise condition of `BamdpRate.priced_loss` contradicts itself for the diagonal
write: no `c`, no `lam` and no set of memories closed under the agent's own play can satisfy it. This is why the price above depends
on the memory. The start is ordinary, and `mean_gap_unbounded` shows the cause. -/
theorem no_constant_price {t : ℝ} (ht : t < 2) {z0 : Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m}
    (hP : z0.2.1.1 = !![1, -1 / 2; -1 / 2, 1]) (hS : (fun i => z0.2.2 i j0) = ![1, 10]) (h0 : z0.1 = (diagPart z0.2.1.1, ![1, 10]))
    {g : ℕ → Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m → Fin 2} (hg : IsGreedy (fun _ z => index' pair t z.1) g)
    (c lam : ℝ) (Inv : Mem (Matrix (Fin 2) (Fin 2) ℝ × (Fin 2 → ℝ)) (Fin 2) m → Prop) (hz0 : Inv z0)
    (hInv : ∀ n z y, Inv z → Inv ((model (lossy diagPart diagPart_meas pair j0 1 one_pos)).upd z (g n z) y))
    (hc : ∀ n z, Inv z → best pair j0 z - paid pair j0 z (g n z) ≤ c + lam * Real.log (1 + var pair z (g n z) / 1)) : False := by
  -- the agent plays the first behaviour whenever its index is the larger one
  have play : ∀ n z, index' pair t z.1 1 < index' pair t z.1 0 → g n z = 0 := fun n z h => by
    have h1 := hg.le n z 0
    generalize g n z = a at h1 ⊢
    fin_cases a
    · rfl
    · exact absurd h (not_lt.2 h1)
  have hP' : z0.1.1 = diagonal fun _ => 1 := by
    rw [h0, hP]; ext i j; fin_cases i <;> fin_cases j <;> simp [diagPart]
  have hs' : z0.1.2 = ![1, 10] := by rw [h0]
  have g0 : g 0 z0 = 0 := play 0 z0 (by
    simp only [index', mean', var', hP', hs', form_diag]
    simp [pair, dotProduct, Fin.sum_univ_two]
    linarith)
  set V := lam * Real.log (1 + pair 0 ⬝ᵥ Belief.stepP 1 (pair 0) z0.2.1.1 *ᵥ pair 0 / 1) with hV
  let u : ℝ := 4 * (|c + V| + 2)
  have hu : 0 < u := by positivity
  let y : m → ℝ := fun _ => 10 + u
  set z1 := (model (lossy diagPart diagPart_meas pair j0 1 one_pos)).upd z0 0 y with hz1
  have i1 : Inv z1 := by have := hInv 0 z0 y hz0; rwa [g0] at this
  have hsp : Belief.spread 1 z0.1.1 (pair 0) = 2 := by
    rw [Belief.spread, hP', form_diag]; simp [pair, Fin.sum_univ_two]; norm_num
  have s1 : z1.1.2 = ![1, 10 + u / 2] := by
    change z0.1.2 + (10 + u - pair 0 ⬝ᵥ z0.1.2) • Belief.gain 1 z0.1.1 (pair 0) = _
    rw [Belief.gain, hsp, hP', hs']
    ext i; fin_cases i
    · simp [pair, dotProduct, Fin.sum_univ_two]
    · simp [pair, dotProduct, Fin.sum_univ_two]; ring
  have p1 : z1.1.1 = diagonal ![1, 1 / 2] := by
    change diagPart (Belief.stepP 1 (pair 0) z0.1.1) = _
    rw [hP', diagPart]; congr 1
    ext i; rw [step_diag]
    fin_cases i
    · simp [pair, Fin.sum_univ_two]
    · simp [pair, Fin.sum_univ_two]; norm_num
  have g1 : g 1 z1 = 0 := play 1 z1 (by
    simp only [index', mean', var', p1, s1, form_diag]
    simp [pair, dotProduct, Fin.sum_univ_two]
    linarith)
  -- the exact readouts after the write
  have e : ∀ a, paid pair j0 z1 a = pair a ⬝ᵥ ![1 - u / 4, 10 + u / 2] := fun a => by
    change pair a ⬝ᵥ (fun i => Belief.stepS 1 (pair 0) y z0.2.1.1 z0.2.2 i j0) = _
    rw [Belief.stepS_col, hS, hP]
    congr 1
    ext i; fin_cases i <;>
      simp [pair, dotProduct, Fin.sum_univ_two, mulVec, Belief.gain, Belief.spread, y] <;> ring
  have h1 := hc 1 z1 i1
  have h2 := paid_le_best pair j0 z1 1
  rw [g1] at h1
  change _ ≤ c + V at h1
  rw [e] at h1 h2
  simp [pair, dotProduct, Fin.sum_univ_two] at h1 h2
  have := le_abs_self (c + V)
  simp only [u] at h1 h2
  linarith

end Blind

end Bamdp.Gaussian

section Axioms
open Bamdp.Gaussian
#print axioms lossy_priced
#print axioms lossy_priced_sd
#print axioms owed_le
#print axioms owed_loss
#print axioms drift_loss
#print axioms mean_gap_unbounded
#print axioms diag_ratio
#print axioms diagonal_priced
#print axioms blur_drift
#print axioms diagonal_loss
#print axioms gap_sq_mean
#print axioms overlap_drift
#print axioms owed_overlap
#print axioms overlap_loss
#print axioms many_own
#print axioms mostly_own_loss
#print axioms mostly_own_rate
#print axioms lossy_loss
#print axioms blind_loss
#print axioms blind_linear
#print axioms diagonal_loses_linearly
#print axioms low_rank_loses_linearly
#print axioms slip_grows_linearly
#print axioms no_constant_price
end Axioms
