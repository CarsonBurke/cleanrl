import BamdpShare

/-!
# One agent with every bound

`Kit` holds three kinds of plan: always follow the log bonus, always follow the capped bonus, try one behaviour for a while and then settle. The agent
compares, for each behaviour, its pay plus the best of these plans or the drawing rule of `BamdpShare` from then on, and takes the largest. By `lookahead`
it earns at least what every one of them does.

* `Kit.bounds`: on one agent, `log (N + 1) ^ 2` for a fixed prior, the square root of `N` up to a logarithm for priors chosen after `N` with bounded gaps
  and variances, the capped rule's bound, and `ρ` times the Bayes optimum's own loss for every Gaussian prior and every `N`, with `ρ = |A|` for the drawing rule with exact predicted losses.
* `Kit.beats_bonus`: for each `N` and `β`, in the world of `probe_beats_bonus`, it earns a multiple of `√(N v)`, less `√v` times a logarithmic term, more than
  every rule that gives up at most `β` standard deviations of predicted pay. This is positive only for large `N`, from about 31000 at `β = 0`.

The agent needs the steps left and the exact values of the plans and of the drawing rule, which is more work than following one of them.
Assumptions are those of `BamdpShare`: the state never affects pay, Gaussian prior and noise, known noise variance, no discount.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
set_option linter.unusedSectionVars false
namespace Bamdp

section Sum
variable {X A O P P' : Type*} [MeasurableSpace X] [MeasurableSpace A] [MeasurableSpace O] [MeasurableSpace P] [MeasurableSpace P']
  [Countable P] [MeasurableSingletonClass P] [Countable P'] [MeasurableSingletonClass P']

instance : MeasurableSingletonClass (P ⊕ P') := ⟨by
  rintro (p | p)
  · rw [← Set.image_singleton]; exact measurableSet_inl_image.2 (measurableSet_singleton p)
  · rw [← Set.image_singleton]; exact measurableSet_inr_image.2 (measurableSet_singleton p)⟩

/-- Two families of plans side by side. A plan stays in its own family. -/
def Plans.sum (F : Plans P X A) (F' : Plans P' X A) : Plans (P ⊕ P') X A where
  act n p x := p.elim (fun p => F.act n p x) fun p => F'.act n p x
  next n p x := p.elim (fun p => .inl (F.next n p x)) fun p => .inr (F'.next n p x)
  act_meas n := by
    refine measurable_from_prod_countable_right fun p => ?_
    rcases p with p | p
    · exact (F.act_meas n).comp (measurable_const.prodMk measurable_id)
    · exact (F'.act_meas n).comp (measurable_const.prodMk measurable_id)
  next_meas n p := by
    rcases p with p | p
    · exact measurable_inl.comp (F.next_meas n p)
    · exact measurable_inr.comp (F'.next_meas n p)

namespace Env
variable {E : Env X A O} {r : O → ℝ} {γ : ℝ≥0} {F : Plans P X A} {F' : Plans P' X A}

lemma planV_inl : ∀ n x p, E.planV r γ (F.sum F') n x (.inl p) = E.planV r γ F n x p
  | 0, _, _ => rfl
  | n + 1, x, p => by
    have h : (fun x' => E.planV r γ (F.sum F') n x' (.inl (F.next n p x'))) = fun x' => E.planV r γ F n x' (F.next n p x') :=
      funext fun x' => planV_inl n x' _
    exact congrArg (fun V => E.backup r γ V x (F.act (n + 1) p x)) h

lemma planV_inr : ∀ n x p, E.planV r γ (F.sum F') n x (.inr p) = E.planV r γ F' n x p
  | 0, _, _ => rfl
  | n + 1, x, p => by
    have h : (fun x' => E.planV r γ (F.sum F') n x' (.inr (F'.next n p x'))) = fun x' => E.planV r γ F' n x' (F'.next n p x') :=
      funext fun x' => planV_inr n x' _
    exact congrArg (fun V => E.backup r γ V x (F'.act (n + 1) p x)) h

/-- If each family has a best plan at every state, so does the union. -/
lemma exists_greedy_sum (hr : Measurable r) (h : ∃ b, IsGreedy (E.planV r γ F) b) (h' : ∃ b, IsGreedy (E.planV r γ F') b) :
    ∃ b, IsGreedy (E.planV r γ (F.sum F')) b := by
  classical
  obtain ⟨b, hb⟩ := h
  obtain ⟨b', hb'⟩ := h'
  have m1 : ∀ n, Measurable fun x => E.planV r γ F n x (b n x) := fun n => (measurable_planV hr n).comp (measurable_id.prodMk (hb.meas n))
  have m2 : ∀ n, Measurable fun x => E.planV r γ F' n x (b' n x) := fun n => (measurable_planV hr n).comp (measurable_id.prodMk (hb'.meas n))
  refine ⟨fun n x => if E.planV r γ F' n x (b' n x) ≤ E.planV r γ F n x (b n x) then .inl (b n x) else .inr (b' n x), fun n => ?_, fun n x p => ?_⟩
  · exact Measurable.ite (measurableSet_le (m2 n) (m1 n)) (measurable_inl.comp (hb.meas n)) (measurable_inr.comp (hb'.meas n))
  · show _ ≤ E.planV r γ (F.sum F') n x (ite _ _ _)
    split_ifs with h
    · rw [planV_inl]
      rcases p with p | p
      · rw [planV_inl]; exact hb.le n x p
      · rw [planV_inr]; exact (hb'.le n x p).trans h
    · rw [planV_inr]
      rcases p with p | p
      · rw [planV_inl]; exact (hb.le n x p).trans (not_le.1 h).le
      · rw [planV_inr]; exact hb'.le n x p

end Env
end Sum

namespace Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {x : A → k → ℝ} {j0 : m}
  {G : Setup S A k m} {B : ℝ} {N : ℕ}

/-- The rules behind the plans: the log bonus, the capped bonus with weight `t`, and a best-looking behaviour to settle on. -/
structure Kit (S : Type*) [MeasurableSpace S] (x : A → k → ℝ) (j0 : m) (N : ℕ) (t c : ℝ) where
  log : ℕ → Mem S k m → A
  log_meas : ∀ n, Measurable (log n)
  log_le : ∀ n z a, paid x j0 z a + logBonus (n + 1) (var x z a) ≤ paid x j0 z (log (n + 1) z) + logBonus (n + 1) (var x z (log (n + 1) z))
  cap : ℕ → Mem S k m → A
  cap_meas : ∀ n, Measurable (cap n)
  cap_le : ∀ n z a, paid x j0 z a + capped t c (Real.log (N + 1)) (var x z a) ≤
    paid x j0 z (cap (n + 1) z) + capped t c (Real.log (N + 1)) (var x z (cap (n + 1) z))
  bst : Mem S k m → A
  bst_meas : Measurable bst
  bst_le : ∀ z a, paid x j0 z a ≤ paid x j0 z (bst z)

lemma exists_kit (S : Type*) [MeasurableSpace S] (x : A → k → ℝ) (j0 : m) (N : ℕ) (t c : ℝ) : Nonempty (Kit S x j0 N t c) := by
  obtain ⟨h, hh⟩ := exists_greedy (Q := fun n (z : Mem S k m) a => paid x j0 z a + logBonus n (var x z a)) fun n a =>
    (paid_meas a).add ((var_meas a).sqrt.const_mul _)
  have mc : Measurable (capped t c (Real.log (N + 1))) := by unfold capped; fun_prop
  obtain ⟨h', hh'⟩ := exists_greedy (Q := fun (_ : ℕ) (z : Mem S k m) a => paid x j0 z a + capped t c (Real.log (N + 1)) (var x z a)) fun n a =>
    (paid_meas a).add (mc.comp (var_meas a))
  obtain ⟨b, hb⟩ := exists_greedy (Q := fun (_ : ℕ) (z : Mem S k m) a => paid x j0 z a) fun _ a => paid_meas a
  exact ⟨⟨h, hh.meas, fun n z a => hh.le (n + 1) z a, h', hh'.meas, fun n z a => hh'.le (n + 1) z a, b 0, hb.meas 0, fun z a => hb.le 0 z a⟩⟩

namespace Kit
variable {t c : ℝ} {p : Mem S k m → A → ℝ}

/-- All plans of the kit. -/
def plans (K : Kit S x j0 N t c) : Plans (Unit ⊕ Unit ⊕ (A × ℕ)) (Mem S k m) A :=
  (solo K.log K.log_meas).sum ((solo K.cap K.cap_meas).sum (trySettle K.bst_meas))

lemma exists_greedy_plans (K : Kit S x j0 N t c) : ∃ b, IsGreedy ((model G).memory.planV (fun y => y j0) 1 K.plans) b := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have h1 : ∀ (h : ℕ → Mem S k m → A) (hh : ∀ n, Measurable (h n)), ∃ g, IsGreedy ((model G).memory.planV (fun y => y j0) 1 (solo h hh)) g :=
    fun h hh => ⟨fun _ _ => (), fun _ => measurable_const, fun _ _ _ => le_rfl⟩
  exact Env.exists_greedy_sum hr (h1 _ _) (Env.exists_greedy_sum hr (h1 _ _) (Env.exists_greedy_trySettle hr))

/-- The better of the best plan and the drawing rule. `b` names the best plan. -/
noncomputable def worth (K : Kit S x j0 N t c) (G : Setup S A k m) (p : Mem S k m → A → ℝ) (b : ℕ → Mem S k m → Unit ⊕ Unit ⊕ (A × ℕ)) (n : ℕ)
    (z : Mem S k m) : ℝ := max ((model G).memory.planV (fun y => y j0) 1 K.plans n z (b n z)) (mixV G p j0 n z)

/-- The combined agent: take the behaviour with the largest pay plus `worth` afterwards. -/
def Takes (K : Kit S x j0 N t c) (G : Setup S A k m) (p : Mem S k m → A → ℝ) (b : ℕ → Mem S k m → Unit ⊕ Unit ⊕ (A × ℕ)) (g : ℕ → Mem S k m → A) : Prop :=
  IsGreedy (fun n z a => (model G).look (fun y => y j0) 1 (K.worth G p b (n - 1)) z a) g

section
variable {K : Kit S x j0 N t c} {b : ℕ → Mem S k m → Unit ⊕ Unit ⊕ (A × ℕ)} (hb : IsGreedy ((model G).memory.planV (fun y => y j0) 1 K.plans) b)
include hb

lemma worth_meas (hp : Chances p) (n : ℕ) : Measurable (K.worth G p b n) :=
  ((Env.measurable_planV (measurable_pi_apply j0) n).comp (measurable_id.prodMk (hb.meas n))).max (mixV_meas hp n)

lemma exists_takes (hp : Chances p) : ∃ g, K.Takes G p b g := exists_lookahead (worth_meas hb hp)

lemma worth_le (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (hp : Chances p) {g} (hg : K.Takes G p b g) (z0 : Mem S k m) (N : ℕ) :
    K.worth G p b N z0 ≤ (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g hg.meas) := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  have bP : ∀ n z q, |(model G).memory.planV (fun y => y j0) 1 K.plans n z q| ≤ _ := fun n z q =>
    abs_le_of_env (hw.nonneg n z) (Env.planV_le_envelope (hw.envelope hr) n z q)
  have bU : ∀ n z, |K.worth G p b n z| ≤ coef 1 (rate G B 1) (Fintype.card m) 0 n * size 1 z := fun n z =>
    abs_max_le_max_abs_abs.trans (max_le (bP n z _) (mixV_env hB hB0 hp n z))
  have mono : ∀ (n : ℕ) (V : Mem S k m → ℝ), Measurable V → (∀ z, |V z| ≤ coef 1 (rate G B 1) (Fintype.card m) 0 n * size 1 z) →
      (∀ z, V z ≤ K.worth G p b n z) → ∀ z a, (model G).look (fun y => y j0) 1 V z a ≤ (model G).look (fun y => y j0) 1 (K.worth G p b n) z a :=
    fun n V mV bV h z a => by
      refine integral_mono (look_integrable hw mV bV z a) (look_integrable hw (worth_meas hb hp n) (bU n) z a) fun y => ?_
      refine mul_le_mul_of_nonneg_right ?_ ((model G).pred_nonneg _ _ _)
      simp only [NNReal.coe_one, one_mul]
      exact add_le_add_right (h _) _
  refine lookahead hB hB0 (worth_meas hb hp) bU (fun z => (max_self (0 : ℝ)).le) (fun n z => ?_) hg z0 N
  rcases le_total ((model G).memory.planV (fun y => y j0) 1 K.plans (n + 1) z (b (n + 1) z)) (mixV G p j0 (n + 1) z) with h | h
  · obtain ⟨a, ha⟩ := mixV_step (G := G) (j0 := j0) hp n z
    refine ⟨a, ?_⟩
    rw [worth, max_eq_right h]
    exact ha.trans (mono n _ (mixV_meas hp n) (mixV_env hB hB0 hp n) (fun _ => le_max_right _ _) z a)
  · refine ⟨K.plans.act (n + 1) (b (n + 1) z) z, ?_⟩
    rw [worth, max_eq_left h, Env.planV, DensityModel.look_eq]
    refine mono n _ ((Env.measurable_planV hr n).comp (measurable_id.prodMk (K.plans.next_meas n _))) (fun z' => bP n z' _)
      (fun z' => (hb.le n z' _).trans (le_max_left _ _)) z _

end

end Kit

/-- **Every bound at once.** `K0` depends on the prior, the features and the noise only. For all `N ≥ 1`, all weights `t > 0` and `c ≥ 0` of the capped
rule, and chances `p` that share the loss within `ρ`, the combined agent
1. loses at most `K0 * log (N + 1) ^ 2` to full knowledge;
2. and at most the square root of `N` with a logarithm, with constants that need only the predicted gaps and a bound `β` on the prior pay variances;
3. and at most what the capped rule is known to lose for a prior chosen after `N`;
4. and at most `ρ` times what any policy `π` loses, so also the Bayes optimum. -/
theorem Kit.bounds (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (z0 : Mem S k m) :
    ∃ K0 : ℝ, 0 ≤ K0 ∧ ∀ N : ℕ, 1 ≤ N → ∀ t c ρ : ℝ, 0 < t → 0 ≤ c → 0 ≤ ρ → ∀ (p : Mem S k m → A → ℝ) (hp : Chances p), Shares x j0 ρ p →
      ∀ (K : Kit S x j0 N t c) (b) (_ : IsGreedy ((model G).memory.planV (fun y => y j0) 1 K.plans) b) (g) (hg : K.Takes G p b g),
      let loss := N * best x j0 z0 - (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N g hg.meas)
      loss ≤ K0 * Real.log (N + 1) ^ 2 ∧
      (∀ β, (∀ a, var x z0 a ≤ β) → loss ≤
        Fintype.card A * √(N * (32 * Real.log (N + 1) * G.v)) + ∑ a, (best x j0 z0 - paid x j0 z0 a) + 16 * Fintype.card A * √β * Real.log (N + 1)) ∧
      (∀ β, (∀ a, var x z0 a ≤ β) → loss ≤
        ∑ a, (best x j0 z0 - paid x j0 z0 a) + Fintype.card A * (√(N * (32 * Real.log (N + 1) * G.v)) + 4 * N * (Real.log (N + 1) / t))
          + N * (16 * Fintype.card A * √β * Real.exp (-Real.log (N + 1)))) ∧
      ∀ π : Policy A (m → ℝ), loss ≤ ρ * (N * best x j0 z0 - (model G).bayesReturn (fun y => y j0) 1 z0 N π) := by
  obtain ⟨K0, hK0, hK⟩ := log_bonus_plan_polylog (P := Unit) (j0 := j0) hx hB hB0 z0
  refine ⟨K0, hK0, fun N hN t c ρ ht hc hρ p hp hS K b hb g hg => ?_⟩
  dsimp only
  have hv := G.v_pos
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hL2 : 1 ≤ 2 * Real.log ((N : ℝ) + 1) := log_two_ge.trans (by
    have : Real.log 2 ≤ Real.log ((N : ℝ) + 1) := Real.log_le_log two_pos (by linarith)
    linarith)
  have hL : 0 < Real.log ((N : ℝ) + 1) := by linarith
  have e0 := K.worth_le hb hB hB0 hp hg z0 N
  have e1 := ((hb.le N z0 (.inl ())).trans (le_max_left _ _)).trans e0
  have e2 := ((hb.le N z0 (.inr (.inl ()))).trans (le_max_left _ _)).trans e0
  have e3 := (le_max_right _ _).trans e0
  rw [Kit.plans, Env.planV_inl] at e1
  rw [Kit.plans, Env.planV_inr, Env.planV_inl] at e2
  refine ⟨?_, fun β hβ => ?_, fun β hβ => ?_, fun π => ?_⟩
  · have h := hK (solo K.log K.log_meas) () (fun _ _ => rfl) (fun n z a => K.log_le n z a) N hN
    linarith
  · have h := log_bonus_plan hx hB hB0 (solo K.log K.log_meas) () (fun _ _ => rfl) (fun n z a => K.log_le n z a) z0 hβ N
    have h2 := owes_le_sqrt (x := x) (j0 := j0) z0 (C := 32 * Real.log (N + 1) * G.v) (by positivity) le_rfl hv N
    simp only [mul_zero, add_zero] at h2
    linarith
  · have h := capped_plan hx hB hB0 (solo K.cap K.cap_meas) () (fun _ _ => rfl) ht hc hL2 (fun n z a => K.cap_le n z a) z0 hβ N
    have h2 := owes_le_sqrt (x := x) (j0 := j0) z0 (C := 32 * Real.log (N + 1) * G.v) (δ := Real.log (N + 1) / t) (by positivity) (by positivity) hv N
    linarith
  · have h := share_ratio hx hB hB0 hp hρ hS N z0 π
    rw [return_draw hB hB0] at h
    linarith

/-- **It also collects the gain over optimism.** In the world of `probe_beats_bonus` the same agent earns a multiple of `√(N v)`, less `√v` times
a logarithmic term, more than every rule that gives up at most `β` standard deviations of predicted pay. -/
theorem Kit.beats_bonus {v : ℝ} (hv : 0 < v) {N : ℕ} (hN : 1 ≤ N) {β : ℝ} (hβ : 0 ≤ β) :
    ∃ (G : Setup Unit (Fin 3) Bool Unit) (x : Fin 3 → Bool → ℝ) (z0 : Mem Unit Bool Unit), G.v = v ∧ (∀ s a, G.φ s a = x a) ∧
      (∀ a, var x z0 a ≤ 21 / 4 * v) ∧ ∀ (h : ℕ → Mem Unit Bool Unit → Fin 3) (hh : ∀ n, Measurable (h n)),
      (∀ n < N, ∀ z a, paid x () z a ≤ paid x () z (h (n + 1) z) + β * √(var x z (h (n + 1) z))) →
      ∀ (t c : ℝ) (p : Mem Unit Bool Unit → Fin 3 → ℝ) (_ : Chances p) (K : Kit Unit x () N t c) (b)
        (_ : IsGreedy ((model G).memory.planV (fun y => y ()) 1 K.plans) b) (g) (hg : K.Takes G p b g),
      (model G).bayesReturn (fun y => y ()) 1 z0 N ((model G).play z0 N h hh) +
          (3 * √2 / (10 * Real.pi) * √(N * v) - √v * (3 * (β + √(2 * Real.log (N + 1))) + 10)) ≤
        (model G).bayesReturn (fun y => y ()) 1 z0 N ((model G).play z0 N g hg.meas) := by
  obtain ⟨G, x, z0, hGv, hx, hvar, H⟩ := probe_beats_bonus hv hN hβ
  refine ⟨G, x, z0, hGv, hx, hvar, fun h hh hi t c p hp K b hb g hg => (H h hh hi K.bst K.bst_meas K.bst_le).trans ?_⟩
  obtain ⟨B, hB0, hB⟩ : ∃ B, 0 ≤ B ∧ ∀ s a i, |G.φ s a i| ≤ B :=
    ⟨∑ p : Fin 3 × Bool, |x p.1 p.2|, Finset.sum_nonneg fun _ _ => abs_nonneg _, fun s a i => by
      rw [hx]; exact Finset.single_le_sum (f := fun p : Fin 3 × Bool => |x p.1 p.2|) (fun _ _ => abs_nonneg _) (Finset.mem_univ (a, i))⟩
  have e := ((hb.le N z0 (.inr (.inr (2, 0)))).trans (le_max_left _ _)).trans (K.worth_le hb hB hB0 hp hg z0 N)
  rwa [Kit.plans, Env.planV_inr, Env.planV_inr] at e

end Gaussian
end Bamdp
#print axioms Bamdp.Gaussian.exists_kit
#print axioms Bamdp.Gaussian.Kit.exists_greedy_plans
#print axioms Bamdp.Gaussian.Kit.exists_takes
#print axioms Bamdp.Gaussian.Kit.bounds
#print axioms Bamdp.Gaussian.Kit.beats_bonus
