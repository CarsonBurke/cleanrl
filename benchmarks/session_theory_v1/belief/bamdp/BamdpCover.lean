import Mathlib.Probability.Kernel.Composition.Comp
import Mathlib.Probability.Kernel.Composition.Lemmas
import Mathlib.Probability.Kernel.Composition.MapComap
import Mathlib.Probability.Kernel.MeasurableLIntegral

/-!
# Sharing the loss over a few options that can stand in for all behaviours

An option covers a behaviour if its outcome, with extra lots that do not depend on the world, can be turned into an outcome of the behaviour.

`cover_ratio`: a rule draws options by the memory. Suppose for every behaviour `b` and memory: loss of a draw ≤ `ρ` (chance that the draw covers `b` + 1/N) (predicted loss of `b`).
Then over `N` draws the rule loses at most `2 ρ` times what any agent loses in `N` tries of behaviours. The agent may use its whole history and draw lots.
`levels_ratio`: such a rule. Draw a level `i ≤ L` with chance proportional to `1 / 2 ^ i`, take the behaviours whose predicted loss is at most `2 ^ i` times the
least, and use one option that covers them all. If it loses at most `D` times the most one of them loses, the factor is `4 D (L + 1)`, for `N ≤ 2 ^ L`. The number of
behaviours does not enter. `levelRule_sum`, `levelRule_meas`: its chances add up to 1 and depend measurably on the memory.

Proof. The competitor waits at its next behaviour `b`. When the rule draws an option that covers `b`, turn what it shows into an outcome of `b` and let the
competitor move on. Else it stays, and the outcome is new only to the rule. So the competitor sees outcomes of the right law, and the rule never knows less. The cost of a step is
charged to the competitor's try, which it pays once. The part with 1/N covers steps on behaviours that are hardly ever covered.

Assumed: finitely many behaviours and options, any measurable space of worlds, outcomes and memories, a memory that carries the right belief (`Mind.bayes`).
`Mind.lists`: options that are lists of tries, with the memory updated after the list. A list is fixed before its first outcome.
The bound compares `N` draws with `N` tries. A draw can be several tries. The rule needs `N` only to set the number of levels.
Whether the factor `L + 1` is needed is open.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal ProbabilityTheory
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Cover

variable {Θ Z A Y : Type*} [MeasurableSpace Θ] [MeasurableSpace Z] [MeasurableSpace Y]

/-- A memory `z` that carries the belief `post z` about the world `θ`. A try of `a` shows an outcome with law `lik a θ`. `bayes`: the belief after an
outcome is the conditional law of the world given the outcome. -/
structure Mind (Θ Z A Y : Type*) [MeasurableSpace Θ] [MeasurableSpace Z] [MeasurableSpace Y] where
  post : Kernel Z Θ
  post_markov : IsMarkovKernel post
  lik : A → Kernel Θ Y
  lik_markov : ∀ a, IsMarkovKernel (lik a)
  upd : A → Z × Y → Z
  upd_meas : ∀ a, Measurable (upd a)
  bayes : ∀ z a (F : Θ × Y → ℝ≥0∞), Measurable F →
    ∫⁻ θ, ∫⁻ y, F (θ, y) ∂lik a θ ∂post z = ∫⁻ y, ∫⁻ θ, F (θ, y) ∂post (upd a (z, y)) ∂(lik a ∘ₖ post) z

attribute [instance] Mind.post_markov Mind.lik_markov

namespace Mind
variable (G : Mind Θ Z A Y)

/-- Law of the next outcome, as the memory predicts it. -/
noncomputable def pred (a : A) : Kernel Z Y := G.lik a ∘ₖ G.post
instance (a : A) : IsMarkovKernel (G.pred a) := by unfold pred; infer_instance

/-- Expected value of `f`, a function of the world, under the belief. -/
noncomputable def think (f : Θ → ℝ≥0∞) (z : Z) : ℝ≥0∞ := ∫⁻ θ, f θ ∂G.post z

variable {E : Type*} [Fintype E]

/-- Expected loss of a rule over `n` draws. In memory `z` it draws option `e` with chance `p z e`. Option `e` loses `cost e θ` in world `θ`. -/
noncomputable def ruleLoss (G : Mind Θ Z E Y) (cost : E → Θ → ℝ≥0∞) (p : Z → E → ℝ≥0∞) : ℕ → Z → ℝ≥0∞
  | 0, _ => 0
  | n + 1, z => ∑ e, p z e * (G.think (cost e) z + ∫⁻ y, ruleLoss G cost p n (G.upd e (z, y)) ∂G.pred e z)

end Mind

/-- Any other agent, in world `θ`. Its state `k` can hold all it saw, the step and its own lots. It takes behaviour `b` with chance `q k b`. -/
structure Rival (B Y K : Type*) [MeasurableSpace Y] [MeasurableSpace K] [Fintype B] where
  q : K → B → ℝ≥0∞
  q_meas : ∀ b, Measurable fun k => q k b
  q_sum : ∀ k, ∑ b, q k b = 1
  next : B → K × Y → K
  next_meas : ∀ b, Measurable (next b)

variable {B K : Type*} [Fintype B] [MeasurableSpace K] {Y' : Type*} [MeasurableSpace Y']

/-- Its expected loss over `n` tries in world `θ`. -/
noncomputable def Rival.loss (R : Rival B Y' K) (lik : B → Kernel Θ Y') (cost : B → Θ → ℝ≥0∞) : ℕ → K → Θ → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, k, θ => ∑ b, R.q k b * (cost b θ + ∫⁻ y, Rival.loss R lik cost n (R.next b (k, y)) θ ∂lik b θ)

section
variable {R : Rival B Y' K} {lik : B → Kernel Θ Y'} [∀ b, IsMarkovKernel (lik b)] {cost : B → Θ → ℝ≥0∞} (hc : ∀ b, Measurable (cost b))

include hc in
lemma rival_meas : ∀ n, Measurable fun q : K × Θ => R.loss lik cost n q.1 q.2
  | 0 => measurable_const
  | n + 1 => by
    simp only [Rival.loss]
    refine Finset.measurable_sum _ fun b _ => ((R.q_meas b).comp measurable_fst).mul (((hc b).comp measurable_snd).add ?_)
    have h1 : Measurable fun q : (K × Θ) × Y' => R.loss lik cost n (R.next b (q.1.1, q.2)) q.1.2 := by
      have := (rival_meas n).comp (((R.next_meas b).comp (measurable_fst.fst.prodMk measurable_snd)).prodMk measurable_fst.snd :
        Measurable fun q : (K × Θ) × Y' => (R.next b (q.1.1, q.2), q.1.2))
      exact this
    exact Measurable.lintegral_kernel_prod_right (κ := (lik b).comap Prod.snd measurable_snd) h1

lemma rival_mono (θ : Θ) : ∀ n k, R.loss lik cost n k θ ≤ R.loss lik cost (n + 1) k θ
  | 0, _ => zero_le
  | n + 1, k => by
    rw [Rival.loss, Rival.loss]
    exact Finset.sum_le_sum fun b _ => mul_le_mul_right (add_le_add le_rfl (lintegral_mono fun y => rival_mono θ n _)) _
end

/-- Option `e` covers behaviour `b` if its outcome, with lots that do not depend on the world, can be turned into an outcome of `b`. -/
def Covers {E : Type*} (G : Mind Θ Z E Y) (lik : B → Kernel Θ Y') (e : E) (b : B) : Prop :=
  ∃ κ : Kernel Y Y', IsMarkovKernel κ ∧ ∀ θ, κ ∘ₘ G.lik e θ = lik b θ

variable {E : Type*} [Fintype E] {G : Mind Θ Z E Y} {costE : E → Θ → ℝ≥0∞} {p : Z → E → ℝ≥0∞} {R : Rival B Y' K} {lik : B → Kernel Θ Y'}
  [∀ b, IsMarkovKernel (lik b)] {cost : B → Θ → ℝ≥0∞} {ρ : ℝ≥0∞} {N : ℕ}

/-- Loss of the rival in its next `n + 1` tries when the first is `b`. -/
noncomputable def first (R : Rival B Y' K) (lik : B → Kernel Θ Y') (cost : B → Θ → ℝ≥0∞) (n : ℕ) (k : K) (b : B) (θ : Θ) : ℝ≥0∞ :=
  cost b θ + ∫⁻ y, R.loss lik cost n (R.next b (k, y)) θ ∂lik b θ

lemma after_meas (hc : ∀ b, Measurable (cost b)) (n : ℕ) (k : K) (b : B) : Measurable fun q : Θ × Y' => R.loss lik cost n (R.next b (k, q.2)) q.1 := by
  have := (rival_meas (R := R) (lik := lik) hc n).comp (((R.next_meas b).comp (measurable_const.prodMk measurable_snd)).prodMk measurable_fst :
    Measurable fun q : Θ × Y' => (R.next b (k, q.2), q.1))
  exact this

lemma first_meas (hc : ∀ b, Measurable (cost b)) (n : ℕ) (k : K) (b : B) : Measurable (first R lik cost n k b) :=
  (hc b).add (Measurable.lintegral_kernel_prod_right (κ := lik b) (after_meas hc n k b))

lemma loss_eq_first (hc : ∀ b, Measurable (cost b)) (n : ℕ) (z : Z) (k : K) :
    ∫⁻ θ, R.loss lik cost (n + 1) k θ ∂G.post z = ∑ b, R.q k b * ∫⁻ θ, first R lik cost n k b θ ∂G.post z := by
  change ∫⁻ θ, ∑ b, R.q k b * first R lik cost n k b θ ∂G.post z = _
  rw [lintegral_finsetSum _ fun b _ => (first_meas (R := R) (lik := lik) hc n k b).const_mul _]
  exact Finset.sum_congr rfl fun b _ => lintegral_const_mul _ (first_meas hc n k b)

/-- The belief after an outcome averages to the belief before it. -/
lemma think_step (e : E) (z : Z) {f : Θ → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ y, ∫⁻ θ, f θ ∂G.post (G.upd e (z, y)) ∂G.pred e z = ∫⁻ θ, f θ ∂G.post z := by
  have h := G.bayes z e (fun q => f q.1) (hf.comp measurable_fst)
  simp only [lintegral_const, measure_univ, mul_one] at h
  exact h.symm

/-- If the draw covers the rival's try, the rival can move on with an outcome of its own law. -/
lemma cover_step {e : E} {b : B} (he : Covers G lik e b) (z : Z) {f : Θ × Y' → ℝ≥0∞} (hf : Measurable f) {r : Z → ℝ≥0∞}
    (hr : ∀ z' y', r z' ≤ ∫⁻ θ, f (θ, y') ∂G.post z') : ∫⁻ y, r (G.upd e (z, y)) ∂G.pred e z ≤ ∫⁻ θ, ∫⁻ y', f (θ, y') ∂lik b θ ∂G.post z := by
  obtain ⟨κ, hκ, h⟩ := he
  have m1 : Measurable fun q : (Θ × Y) × Y' => f (q.1.1, q.2) := hf.comp (measurable_fst.fst.prodMk measurable_snd)
  have m2 : Measurable fun q : Θ × Y => ∫⁻ y', f (q.1, y') ∂κ q.2 := Measurable.lintegral_kernel_prod_right (κ := κ.comap Prod.snd measurable_snd) m1
  calc _ ≤ ∫⁻ y, ∫⁻ θ, ∫⁻ y', f (θ, y') ∂κ y ∂G.post (G.upd e (z, y)) ∂G.pred e z := lintegral_mono fun y => by
        rw [lintegral_lintegral_swap (f := fun θ y' => f (θ, y')) hf.aemeasurable]
        calc r (G.upd e (z, y)) = ∫⁻ _, r (G.upd e (z, y)) ∂κ y := by simp
          _ ≤ _ := lintegral_mono fun y' => hr _ y'
    _ = ∫⁻ θ, ∫⁻ y, ∫⁻ y', f (θ, y') ∂κ y ∂G.lik e θ ∂G.post z := (G.bayes z e _ m2).symm
    _ = _ := lintegral_congr fun θ => by
        have m : Measurable fun y' => f (θ, y') := hf.comp (measurable_const.prodMk measurable_id)
        rw [← h θ, Measure.lintegral_bind κ.aemeasurable m.aemeasurable]

section Main
variable (hc : ∀ b, Measurable (cost b)) (hp : ∀ z, ∑ e, p z e = 1)
    (hcov : ∀ z b, ∑ e, p z e * G.think (costE e) z ≤ ρ * ((∑ e, if Covers G lik e b then p z e else 0) + (N : ℝ≥0∞)⁻¹) * G.think (cost b) z)

include hc hp hcov in
lemma cover_first : ∀ (n : ℕ) (z : Z) (k : K) (b : B),
    G.ruleLoss costE p (n + 1) z ≤ ρ * (1 + (n + 1 : ℕ) * (N : ℝ≥0∞)⁻¹) * ∫⁻ θ, first R lik cost n k b θ ∂G.post z := by
  intro n
  induction n with
  | zero =>
    intro z k b
    have e : ∀ θ, first R lik cost 0 k b θ = cost b θ := fun θ => by simp [first, Rival.loss]
    simp only [Mind.ruleLoss, lintegral_zero, add_zero, e]
    refine (hcov z b).trans (mul_le_mul_left (mul_le_mul_right (add_le_add ?_ (by simp)) _) _)
    rw [← hp z]
    exact Finset.sum_le_sum fun e _ => by split_ifs; exacts [le_rfl, zero_le]
  | succ n ih =>
    intro z k b
    set c := ρ * (1 + (n + 1 : ℕ) * (N : ℝ≥0∞)⁻¹) with hcd
    set a := G.think (cost b) z with ha
    set Q := ∫⁻ θ, ∫⁻ y, R.loss lik cost (n + 1) (R.next b (k, y)) θ ∂lik b θ ∂G.post z with hQ
    have hW : ∫⁻ θ, first R lik cost (n + 1) k b θ ∂G.post z = a + Q := lintegral_add_left (hc b) _
    have hT : ∀ z' k', G.ruleLoss costE p (n + 1) z' ≤ c * ∫⁻ θ, R.loss lik cost (n + 1) k' θ ∂G.post z' := fun z' k' => by
      rw [loss_eq_first hc, Finset.mul_sum]
      calc _ = ∑ b, R.q k' b * G.ruleLoss costE p (n + 1) z' := by rw [← Finset.sum_mul, R.q_sum, one_mul]
        _ ≤ _ := Finset.sum_le_sum fun b _ => by rw [mul_left_comm]; exact mul_le_mul_right (ih z' k' b) _
    have h1 : ∀ e, ∫⁻ y, G.ruleLoss costE p (n + 1) (G.upd e (z, y)) ∂G.pred e z ≤ c * if Covers G lik e b then Q else a + Q := fun e => by
      split_ifs with he
      · have m := after_meas (R := R) (lik := lik) hc (n + 1) k b
        refine (cover_step he z (f := fun q => c * R.loss lik cost (n + 1) (R.next b (k, q.2)) q.1) (m.const_mul c) (r := G.ruleLoss costE p (n + 1)) fun z' y' => ?_).trans (le_of_eq ?_)
        · have m3 : Measurable fun θ => R.loss lik cost (n + 1) (R.next b (k, y')) θ := m.comp (measurable_id.prodMk measurable_const)
          exact (hT z' _).trans (le_of_eq (lintegral_const_mul c m3).symm)
        · have m4 : Measurable fun θ => ∫⁻ y, R.loss lik cost (n + 1) (R.next b (k, y)) θ ∂lik b θ :=
            Measurable.lintegral_kernel_prod_right (κ := lik b) (f := fun θ y => R.loss lik cost (n + 1) (R.next b (k, y)) θ) m
          refine Eq.trans (lintegral_congr fun θ => ?_) (lintegral_const_mul c m4)
          have m5 : Measurable fun y => R.loss lik cost (n + 1) (R.next b (k, y)) θ := m.comp (measurable_const.prodMk measurable_id)
          exact lintegral_const_mul c m5
      · rw [← hW, ← think_step e z (first_meas hc (n + 1) k b)]
        have m : Measurable fun y => ∫⁻ θ, first R lik cost (n + 1) k b θ ∂G.post (G.upd e (z, y)) :=
          ((Measurable.lintegral_kernel (κ := G.post) (first_meas (R := R) (lik := lik) hc (n + 1) k b)).comp (G.upd_meas e)).comp (measurable_const.prodMk measurable_id)
        rw [← lintegral_const_mul _ m]
        refine lintegral_mono fun y => (ih _ k b).trans (mul_le_mul_right (lintegral_mono fun θ => add_le_add le_rfl (lintegral_mono fun y => rival_mono θ n _)) _)
    rw [hW, Mind.ruleLoss]
    set P := ∑ e, if Covers G lik e b then p z e else 0 with hP
    have hcρ : ρ ≤ c := by rw [hcd]; exact le_mul_of_one_le_right zero_le le_self_add
    have h2 : P * a + ∑ e, p z e * (if Covers G lik e b then Q else a + Q) = a + Q := by
      rw [hP, Finset.sum_mul, ← Finset.sum_add_distrib]
      calc _ = ∑ e, p z e * (a + Q) := Finset.sum_congr rfl fun e _ => by split_ifs <;> ring
        _ = _ := by rw [← Finset.sum_mul, hp, one_mul]
    calc _ = ∑ e, p z e * G.think (costE e) z + ∑ e, p z e * ∫⁻ y, G.ruleLoss costE p (n + 1) (G.upd e (z, y)) ∂G.pred e z := by
          simp only [mul_add, Finset.sum_add_distrib]
      _ ≤ ρ * (P + (N : ℝ≥0∞)⁻¹) * a + ∑ e, p z e * (c * if Covers G lik e b then Q else a + Q) :=
          add_le_add (hcov z b) (Finset.sum_le_sum fun e _ => mul_le_mul_right (h1 e) _)
      _ = ρ * (P * a) + ρ * (N : ℝ≥0∞)⁻¹ * a + c * ∑ e, p z e * (if Covers G lik e b then Q else a + Q) := by
          rw [Finset.mul_sum]; congr 1
          · ring
          · exact Finset.sum_congr rfl fun e _ => mul_left_comm _ _ _
      _ ≤ c * (P * a) + ρ * (N : ℝ≥0∞)⁻¹ * (a + Q) + c * ∑ e, p z e * (if Covers G lik e b then Q else a + Q) := by
          gcongr; exact le_self_add
      _ = c * (P * a + ∑ e, p z e * (if Covers G lik e b then Q else a + Q)) + ρ * (N : ℝ≥0∞)⁻¹ * (a + Q) := by ring
      _ = _ := by rw [h2, hcd]; push_cast; ring

end Main

/-- Suppose that in every memory the expected loss of a draw is at most `ρ` times the predicted loss of any behaviour `b`, times the chance that the draw
covers `b` plus `1 / N`. Then over `N` draws the rule loses at most `2 ρ` times what any agent loses in `N` tries. -/
theorem cover_ratio (hc : ∀ b, Measurable (cost b)) (_ : ∀ e, Measurable (costE e)) (_ : ∀ e, Measurable fun z => p z e) (hp : ∀ z, ∑ e, p z e = 1)
    (hcov : ∀ z b, ∑ e, p z e * G.think (costE e) z ≤ ρ * ((∑ e, if Covers G lik e b then p z e else 0) + (N : ℝ≥0∞)⁻¹) * G.think (cost b) z)
    (hN : N ≠ 0) (z : Z) (k : K) : G.ruleLoss costE p N z ≤ 2 * ρ * ∫⁻ θ, R.loss lik cost N k θ ∂G.post z := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN
  rw [loss_eq_first hc, Finset.mul_sum]
  have h1 : ρ * (1 + ((n + 1 : ℕ) : ℝ≥0∞) * ((n + 1 : ℕ) : ℝ≥0∞)⁻¹) = 2 * ρ := by
    rw [ENNReal.mul_inv_cancel (by simp) (ENNReal.natCast_ne_top _), one_add_one_eq_two, mul_comm]
  calc _ = ∑ b, R.q k b * G.ruleLoss costE p (n + 1) z := by rw [← Finset.sum_mul, R.q_sum, one_mul]
    _ ≤ _ := Finset.sum_le_sum fun b _ => by
        rw [mul_left_comm, ← h1]; exact mul_le_mul_right (cover_first hc hp hcov n z k b) _

/-! ### Drawing a level of loss -/

section Levels
variable [Nonempty B]

/-- The least predicted loss of a behaviour. -/
noncomputable def low (G : Mind Θ Z E Y) (cost : B → Θ → ℝ≥0∞) (z : Z) : ℝ≥0∞ := Finset.univ.inf' Finset.univ_nonempty fun b => G.think (cost b) z

/-- Behaviours whose predicted loss is at most `2 ^ i` times the least. -/
noncomputable def level (G : Mind Θ Z E Y) (cost : B → Θ → ℝ≥0∞) (i : ℕ) (z : Z) : Finset B := Finset.univ.filter fun b => G.think (cost b) z ≤ 2 ^ i * low G cost z

/-- Draw level `i ≤ L` with chance proportional to `1 / 2 ^ i`, then take the option for that level. -/
noncomputable def levelRule (G : Mind Θ Z E Y) (cost : B → Θ → ℝ≥0∞) (o : Finset B → E) (L : ℕ) (z : Z) (e : E) : ℝ≥0∞ :=
  ∑ i ∈ Finset.range (L + 1), (2 ^ i * ∑ j ∈ Finset.range (L + 1), (2 ^ j)⁻¹)⁻¹ * if o (level G cost i z) = e then 1 else 0

lemma think_meas {f : Θ → ℝ≥0∞} (hf : Measurable f) : Measurable (G.think f) := hf.lintegral_kernel

lemma levelRule_meas (hc : ∀ b, Measurable (cost b)) (o : Finset B → E) (L : ℕ) (e : E) : Measurable fun z => levelRule G cost o L z e := by
  have hlow : Measurable (low G cost) := by
    have e : low G cost = fun z => ⨅ b, G.think (cost b) z := funext fun z => Finset.inf'_univ_eq_ciInf _
    rw [e]; exact Measurable.iInf fun b => think_meas (hc b)
  refine Finset.measurable_sum _ fun i _ => measurable_const.mul ?_
  have h : ∀ S : Finset B, MeasurableSet {z | level G cost i z = S} := fun S => by
    have e : {z | level G cost i z = S} = ⋂ b, {z | G.think (cost b) z ≤ 2 ^ i * low G cost z ↔ b ∈ S} := by
      ext z; simp [level, Finset.ext_iff]
    rw [e]
    refine MeasurableSet.iInter fun b => ?_
    have m : MeasurableSet {z | G.think (cost b) z ≤ 2 ^ i * low G cost z} := measurableSet_le (think_meas (hc b)) (hlow.const_mul _)
    by_cases hb : b ∈ S
    · simpa [hb] using m
    · simp only [hb, iff_false]; exact m.compl
  have e2 : (fun z => if o (level G cost i z) = e then (1 : ℝ≥0∞) else 0) = fun z => ∑ S : Finset B, {z | level G cost i z = S}.indicator (fun _ => if o S = e then 1 else 0) z := by
    funext z; simp [Set.indicator]
  rw [e2]
  exact Finset.measurable_sum _ fun S _ => measurable_const.indicator (h S)

lemma geom_sum_pos (L : ℕ) : 1 ≤ ∑ j ∈ Finset.range (L + 1), ((2 : ℝ≥0∞) ^ j)⁻¹ :=
  (le_of_eq (by simp)).trans (Finset.single_le_sum (f := fun j => ((2 : ℝ≥0∞) ^ j)⁻¹) (fun _ _ => zero_le) (Finset.mem_range.2 (Nat.succ_pos L)))

lemma geom_sum_fin (L : ℕ) : ∑ j ∈ Finset.range (L + 1), ((2 : ℝ≥0∞) ^ j)⁻¹ ≠ ∞ :=
  ENNReal.sum_ne_top.2 fun j _ => ENNReal.inv_ne_top.2 (pow_ne_zero _ (by norm_num))

lemma levelRule_sum (o : Finset B → E) (L : ℕ) (z : Z) : ∑ e, levelRule G cost o L z e = 1 := by
  simp only [levelRule]
  rw [Finset.sum_comm]
  simp only [← Finset.mul_sum, Finset.sum_ite_eq, Finset.mem_univ, if_true, mul_one]
  have h : ∀ i, (2 ^ i * ∑ j ∈ Finset.range (L + 1), ((2 : ℝ≥0∞) ^ j)⁻¹)⁻¹ = (2 ^ i)⁻¹ * (∑ j ∈ Finset.range (L + 1), ((2 : ℝ≥0∞) ^ j)⁻¹)⁻¹ := fun i =>
    ENNReal.mul_inv (Or.inr (geom_sum_fin L)) (Or.inl (ENNReal.pow_ne_top (by norm_num)))
  simp only [h]
  rw [← Finset.sum_mul, ENNReal.mul_inv_cancel (ne_of_gt (zero_lt_one.trans_le (geom_sum_pos L))) (geom_sum_fin L)]

/-- `o S` is an option that covers every behaviour in `S` and loses at most `D` times the most that one of them loses. If there is such an option for every
set of behaviours, the level rule loses at most `4 D (L + 1)` times what any agent loses, for `N ≤ 2 ^ L`. The number of behaviours does not enter. -/
theorem levels_ratio (hc : ∀ b, Measurable (cost b)) (hcE : ∀ e, Measurable (costE e)) (o : Finset B → E) {D : ℝ≥0∞} (hcv : ∀ S, ∀ b ∈ S, Covers G lik (o S) b)
    (ho : ∀ (S : Finset B) z t, S.Nonempty → (∀ b ∈ S, G.think (cost b) z ≤ t) → G.think (costE (o S)) z ≤ D * t)
    {L : ℕ} (hL : N ≤ 2 ^ L) (hN : N ≠ 0) (z : Z) (k : K) :
    G.ruleLoss costE (levelRule G cost o L) N z ≤ 4 * D * (L + 1 : ℕ) * ∫⁻ θ, R.loss lik cost N k θ ∂G.post z := by
  have h := cover_ratio (G := G) (costE := costE) (p := levelRule G cost o L) (R := R) (lik := lik) (ρ := 2 * D * (L + 1 : ℕ)) (N := N) hc hcE
    (levelRule_meas hc o L)
    (levelRule_sum o L) (fun z b => ?_) hN z k
  · refine h.trans (le_of_eq ?_); ring
  set l := low G cost z with hl
  set s := ∑ j ∈ Finset.range (L + 1), ((2 : ℝ≥0∞) ^ j)⁻¹ with hs
  have hs1 : s⁻¹ ≤ 1 := ENNReal.inv_le_one.2 (geom_sum_pos L)
  have hw : ∀ i, ((2 : ℝ≥0∞) ^ i * s)⁻¹ = (2 ^ i)⁻¹ * s⁻¹ := fun i => ENNReal.mul_inv (Or.inr (geom_sum_fin L)) (Or.inl (ENNReal.pow_ne_top (by norm_num)))
  have h2 : ∀ i, ((2 : ℝ≥0∞) ^ i)⁻¹ * 2 ^ i = 1 := fun i => ENNReal.inv_mul_cancel (pow_ne_zero _ (by norm_num)) (ENNReal.pow_ne_top (by norm_num))
  have hne : ∀ i, (level G cost i z).Nonempty := fun i => by
    obtain ⟨b, -, hb⟩ := Finset.exists_mem_eq_inf' (s := (Finset.univ : Finset B)) Finset.univ_nonempty fun b => G.think (cost b) z
    refine ⟨b, Finset.mem_filter.2 ⟨Finset.mem_univ _, ?_⟩⟩
    rw [← hb]; exact le_mul_of_one_le_left zero_le (one_le_pow₀ (by norm_num))
  have hloss : ∑ e, levelRule G cost o L z e * G.think (costE e) z ≤ D * (L + 1 : ℕ) * (s⁻¹ * l) := by
    simp only [levelRule, Finset.sum_mul]
    rw [Finset.sum_comm]
    have h3 : ∀ i, ∑ e, (2 ^ i * s)⁻¹ * (if o (level G cost i z) = e then 1 else 0) * G.think (costE e) z ≤ D * (s⁻¹ * l) := fun i => by
      simp only [mul_ite, mul_one, mul_zero, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, if_true]
      calc _ ≤ (2 ^ i * s)⁻¹ * (D * (2 ^ i * l)) := mul_le_mul_right (ho _ z _ (hne i) fun b hb => (Finset.mem_filter.1 hb).2) _
        _ = ((2 ^ i)⁻¹ * 2 ^ i) * (D * (s⁻¹ * l)) := by rw [hw]; ring
        _ = _ := by rw [h2, one_mul]
    refine (Finset.sum_le_card_nsmul _ _ _ fun i _ => h3 i).trans (le_of_eq ?_)
    rw [Finset.card_range, nsmul_eq_mul]; ring
  refine hloss.trans ?_
  set P := ∑ e, if Covers G lik e b then levelRule G cost o L z e else 0
  have hP : ∀ i ≤ L, b ∈ level G cost i z → (2 ^ i * s)⁻¹ ≤ P := fun i hi hb => by
    refine le_trans ?_ (Finset.single_le_sum (f := fun e => if Covers G lik e b then levelRule G cost o L z e else 0) (fun _ _ => zero_le) (Finset.mem_univ (o (level G cost i z))))
    simp only [if_pos (hcv _ b hb)]
    refine le_trans (le_of_eq ?_) (Finset.single_le_sum (f := fun j => (2 ^ j * s)⁻¹ * if o (level G cost j z) = o (level G cost i z) then (1 : ℝ≥0∞) else 0)
      (fun _ _ => zero_le) (Finset.mem_range.2 (Nat.lt_succ_of_le hi)))
    simp
  have key : s⁻¹ * l ≤ 2 * (P + (N : ℝ≥0∞)⁻¹) * G.think (cost b) z := by
    by_cases hb : ∃ i ≤ L, b ∈ level G cost i z
    · classical
      have hf := Nat.find_spec hb
      set i := Nat.find hb with hi
      have h4 : s⁻¹ * l ≤ 2 * (2 ^ i * s)⁻¹ * G.think (cost b) z := by
        rcases Nat.eq_zero_or_pos i with h0 | h0
        · rw [h0, pow_zero, one_mul]
          calc s⁻¹ * l ≤ s⁻¹ * G.think (cost b) z := mul_le_mul_right (Finset.inf'_le _ (Finset.mem_univ b)) _
            _ ≤ _ := mul_le_mul_left (le_mul_of_one_le_left zero_le (by norm_num)) _
        · have h5 := Nat.find_min hb (Nat.sub_lt h0 one_pos)
          have h6 : 2 ^ (i - 1) * l ≤ G.think (cost b) z := by
            by_contra h7
            exact h5 ⟨(Nat.sub_le _ _).trans hf.1, Finset.mem_filter.2 ⟨Finset.mem_univ _, (not_le.1 h7).le⟩⟩
          calc s⁻¹ * l = ((2 ^ i)⁻¹ * 2 ^ i) * (s⁻¹ * l) := by rw [h2, one_mul]
            _ = 2 * (2 ^ i * s)⁻¹ * (2 ^ (i - 1) * l) := by rw [hw]; nth_rw 2 [← Nat.sub_add_cancel h0]; rw [pow_succ]; ring
            _ ≤ _ := mul_le_mul_right h6 _
      refine h4.trans (mul_le_mul_left (mul_le_mul_right ((hP i hf.1 hf.2).trans le_self_add) _) _)
    · have h4 : 2 ^ L * l ≤ G.think (cost b) z := by
        by_contra h7
        exact hb ⟨L, le_rfl, Finset.mem_filter.2 ⟨Finset.mem_univ _, (not_le.1 h7).le⟩⟩
      have hN0 : (N : ℝ≥0∞) ≠ 0 := by exact_mod_cast hN
      calc s⁻¹ * l ≤ 1 * l := mul_le_mul_left hs1 _
        _ = (N : ℝ≥0∞)⁻¹ * (N * l) := by rw [← mul_assoc, ENNReal.inv_mul_cancel hN0 (ENNReal.natCast_ne_top _)]
        _ ≤ (N : ℝ≥0∞)⁻¹ * G.think (cost b) z := mul_le_mul_right ((mul_le_mul_left (by exact_mod_cast hL) _).trans h4) _
        _ ≤ _ := mul_le_mul_left (le_add_self.trans (le_mul_of_one_le_left zero_le (by norm_num))) _
  calc D * (L + 1 : ℕ) * (s⁻¹ * l) ≤ D * (L + 1 : ℕ) * (2 * (P + (N : ℝ≥0∞)⁻¹) * G.think (cost b) z) := mul_le_mul_right key _
    _ = _ := by ring

end Levels

/-! ### Options that are fixed lists of tries -/

namespace Mind
variable {A : Type*} (G : Mind Θ Z A Y)

/-- Outcomes of a list of tries. -/
noncomputable def likM : ∀ M, (Fin M → A) → Kernel Θ (Fin M → Y)
  | 0, _ => Kernel.const Θ (Measure.dirac Fin.elim0)
  | M + 1, e => ((G.lik (e 0)) ×ₖ (likM M (Fin.tail e))).map fun q => Fin.cons q.1 q.2

/-- The memory after them. -/
def updM : ∀ M, (Fin M → A) → Z × (Fin M → Y) → Z
  | 0, _, q => q.1
  | M + 1, e, q => updM M (Fin.tail e) (G.upd (e 0) (q.1, q.2 0), Fin.tail q.2)

lemma cons_meas {M : ℕ} : Measurable fun q : Y × (Fin M → Y) => (Fin.cons q.1 q.2 : Fin (M + 1) → Y) := by
  refine measurable_pi_iff.2 fun i => ?_
  refine Fin.cases ?_ (fun i => ?_) i
  · simpa using measurable_fst
  · have h : Measurable fun q : Y × (Fin M → Y) => q.2 i := by fun_prop
    simpa using h

lemma tail_meas {M : ℕ} : Measurable fun q : Fin (M + 1) → Y => (Fin.tail q : Fin M → Y) := measurable_pi_iff.2 fun i => measurable_pi_apply i.succ

lemma likM_markov : ∀ M e, IsMarkovKernel (G.likM M e)
  | 0, _ => by unfold likM; infer_instance
  | M + 1, e => by
    have := likM_markov M (Fin.tail e)
    rw [likM]; exact Kernel.IsMarkovKernel.map _ cons_meas

lemma updM_meas : ∀ M e, Measurable (G.updM M e)
  | 0, _ => measurable_fst
  | M + 1, e => (updM_meas M (Fin.tail e)).comp (((G.upd_meas (e 0)).comp (measurable_fst.prodMk ((measurable_pi_apply 0).comp measurable_snd))).prodMk (tail_meas.comp measurable_snd))

lemma likM_succ {M : ℕ} (e : Fin (M + 1) → A) (θ : Θ) {g : (Fin (M + 1) → Y) → ℝ≥0∞} (hg : Measurable g) :
    ∫⁻ x, g x ∂G.likM (M + 1) e θ = ∫⁻ y, ∫⁻ x, g (Fin.cons y x) ∂G.likM M (Fin.tail e) θ ∂G.lik (e 0) θ := by
  have := G.likM_markov M (Fin.tail e)
  have m : Measurable fun q : Y × (Fin M → Y) => g (Fin.cons q.1 q.2) := hg.comp cons_meas
  rw [likM, Kernel.lintegral_map _ cons_meas _ hg, Kernel.lintegral_prod _ _ _ m]

lemma bayesM : ∀ M z (e : Fin M → A) (F : Θ × (Fin M → Y) → ℝ≥0∞), Measurable F →
    ∫⁻ θ, ∫⁻ y, F (θ, y) ∂G.likM M e θ ∂G.post z = ∫⁻ y, ∫⁻ θ, F (θ, y) ∂G.post (G.updM M e (z, y)) ∂(G.likM M e ∘ₖ G.post) z := by
  intro M
  induction M with
  | zero =>
    intro z e F hF
    have m : Measurable fun y : Fin 0 → Y => ∫⁻ θ, F (θ, y) ∂G.post (G.updM 0 e (z, y)) := by
      simp only [updM]; exact Measurable.lintegral_prod_left' hF
    rw [Kernel.lintegral_comp _ _ _ m]
    have m2 : ∀ θ, Measurable fun y : Fin 0 → Y => F (θ, y) := fun θ => hF.comp (measurable_const.prodMk measurable_id)
    have e1 : ∀ θ, ∫⁻ y, F (θ, y) ∂G.likM 0 e θ = F (θ, Fin.elim0) := fun θ => lintegral_dirac' _ (m2 θ)
    have e2 : ∀ θ, ∫⁻ y, ∫⁻ θ, F (θ, y) ∂G.post (G.updM 0 e (z, y)) ∂G.likM 0 e θ = ∫⁻ θ, F (θ, Fin.elim0) ∂G.post z := fun θ => lintegral_dirac' _ m
    simp only [e1, e2, lintegral_const, measure_univ, mul_one]
  | succ M ih =>
    intro z e F hF
    have hmk := G.likM_markov M (Fin.tail e)
    set H : (Fin (M + 1) → Y) → ℝ≥0∞ := fun y => ∫⁻ θ, F (θ, y) ∂G.post (G.updM (M + 1) e (z, y)) with hH
    have mH : Measurable H := by
      have h1 : Measurable fun y : Fin (M + 1) → Y => G.updM (M + 1) e (z, y) := (G.updM_meas _ e).comp (measurable_const.prodMk measurable_id)
      exact Measurable.lintegral_kernel_prod_right (κ := G.post.comap _ h1) (f := fun y θ => F (θ, y)) (hF.comp measurable_swap)
    have m1 : ∀ {F : Θ × (Fin (M + 1) → Y) → ℝ≥0∞}, Measurable F → Measurable fun q : Θ × Y => ∫⁻ x, F (q.1, Fin.cons q.2 x) ∂G.likM M (Fin.tail e) q.1 := fun {F} hF => by
      have h1 : Measurable fun q : (Θ × Y) × (Fin M → Y) => F (q.1.1, Fin.cons q.1.2 q.2) :=
        hF.comp (measurable_fst.fst.prodMk (cons_meas.comp (measurable_fst.snd.prodMk measurable_snd)))
      exact Measurable.lintegral_kernel_prod_right (κ := (G.likM M (Fin.tail e)).comap Prod.fst measurable_fst) (f := fun q x => F (q.1, Fin.cons q.2 x)) h1
    have e1 : ∀ {F : Θ × (Fin (M + 1) → Y) → ℝ≥0∞}, Measurable F → ∫⁻ θ, ∫⁻ y, F (θ, y) ∂G.likM (M + 1) e θ ∂G.post z =
        ∫⁻ y, ∫⁻ θ, ∫⁻ x, F (θ, Fin.cons y x) ∂G.likM M (Fin.tail e) θ ∂G.post (G.upd (e 0) (z, y)) ∂(G.lik (e 0) ∘ₖ G.post) z := fun {F} hF => by
      rw [← G.bayes z (e 0) _ (m1 hF)]
      exact lintegral_congr fun θ => G.likM_succ e θ (g := fun y => F (θ, y)) (hF.comp (measurable_const.prodMk measurable_id))
    rw [e1 hF, Kernel.lintegral_comp _ _ _ mH, e1 (F := fun q => H q.2) (mH.comp measurable_snd)]
    refine lintegral_congr fun y => ?_
    have m3 : Measurable fun x : Fin M → Y => H (Fin.cons y x) := mH.comp (cons_meas.comp (measurable_const.prodMk measurable_id))
    rw [ih _ (Fin.tail e) (fun q => F (q.1, Fin.cons y q.2)) (hF.comp (measurable_fst.prodMk (cons_meas.comp (measurable_const.prodMk measurable_snd)))),
      ← Kernel.lintegral_comp _ _ _ m3]
    refine lintegral_congr fun x => ?_
    simp only [hH, updM, Fin.cons_zero, Fin.tail_cons]

/-- The same memory with lists of `M` tries as options. -/
noncomputable def lists (M : ℕ) : Mind Θ Z (Fin M → A) (Fin M → Y) where
  post := G.post
  post_markov := inferInstance
  lik := G.likM M
  lik_markov := G.likM_markov M
  upd := G.updM M
  upd_meas := G.updM_meas M
  bayes z e F hF := G.bayesM M z e F hF

end Mind

end Cover
end Bamdp

#print axioms Bamdp.Cover.cover_ratio
#print axioms Bamdp.Cover.levels_ratio
#print axioms Bamdp.Cover.Mind.lists
