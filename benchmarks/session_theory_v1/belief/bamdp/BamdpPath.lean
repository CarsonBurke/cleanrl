import BamdpFeature

/-!
# Episodes with features: a factor in the number of features and steps

Episodes of `T` steps. Moves are known and leave nothing to chance, so a behaviour `a` fixes the features `x (a, h)` it has at each step `h`, `d` numbers each. Step `h` shows `W x (a, h)` plus
normal noise, independent over steps, with the Gaussian belief about `W` of `BamdpGauss`. A behaviour may lose any measurable function of `W` per episode, for example reward lost
against knowing `W`. The prior covariance is positive definite.

`path_ratio`: a rule loses at most `4 T d² (⌈log₂ N⌉ + 1)` times what any other agent loses, for every prior mean, covariance and noise level. The number of behaviours and of
states does not enter. `BamdpTarget` has `1 + T S A` targets for the same purpose.

Why. For each set of behaviours and each step `h` take `d` of its members whose features at step `h` give those of every other member with weights in [-1, 1], and play each `d` times. Step `h` of a
behaviour is then a weighted sum of step `h` of those episodes, plus noise (`mimic`). Different steps use different episodes, so their noise is independent and the whole
episode is matched (`lots_cover`). Then the level rule of `BamdpCover` applies.

What it does not say.
* The left side is the loss of `N` draws of `T d²` episodes each, against `N` episodes of the other agent. `path_ratio_episodes` gives both `N T d²` episodes, with the same factor.
* The rule fixes its `T d²` episodes before the first of them and needs `N` to within a factor 2.
* A behaviour is fixed for the whole episode. The other agent does not react within an episode to what it sees there, only between episodes.
* Moves with chance are not covered, and *expected* features do not tell enough. With `d = 1`, behaviour A always meets the feature `p`, behaviour B meets the feature 1 with chance `p` and else 0. Both
  expect `p`. After about `1 / p` episodes B has seen `W` once with noise 1. A needs about `1 / p²` episodes for that. Let A and B lose 1 each time, and let many
  other behaviours each bet on a range for `W`, which loses little once `W` is known that well. A rule that sees only expected features cannot tell A from B. With many copies of A and one of B, in unknown order, drawing at random does not help either, and it loses about
  `1 / p` times more than playing B, up to logarithms. (By hand, not in Lean.) So the spread of the features matters, not only the mean. With chance in the moves a bound in `d` and `T` alone is open here.
* Finitely many behaviours, one weight matrix `W` for all steps, features that do not depend on `W`. `T` and one `d` come from the proof (`BamdpDesign` has about `d log₂ (d T)` for `T d²`). No lower bound is shown.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal ProbabilityTheory
set_option linter.unusedSectionVars false
namespace Bamdp

namespace Cover.Mind
variable {Θ Z A E Y : Type*} [MeasurableSpace Θ] [MeasurableSpace Z] [MeasurableSpace Y]

/-- The outcomes of a list are independent given the world. -/
lemma likM_pi (G : Mind Θ Z A Y) (θ : Θ) : ∀ (M : ℕ) (e : Fin M → A), G.likM M e θ = Measure.pi fun n => G.lik (e n) θ
  | 0, e => by
    refine (Measure.pi_eq fun s hs => ?_).symm
    change Measure.dirac Fin.elim0 _ = _
    rw [Measure.dirac_apply' _ (MeasurableSet.univ_pi hs)]; simp [Set.indicator, Set.mem_pi]
  | M + 1, e => by
    refine (Measure.pi_eq fun s hs => ?_).symm
    have := G.likM_markov M (Fin.tail e)
    have h1 : (fun q : Y × (Fin M → Y) => (Fin.cons q.1 q.2 : Fin (M + 1) → Y)) ⁻¹' Set.univ.pi s = s 0 ×ˢ Set.univ.pi (Fin.tail s) := by
      ext q; simp [Set.mem_pi, Fin.forall_fin_succ, Fin.tail]
    rw [likM, Kernel.map_apply' _ cons_meas _ (MeasurableSet.univ_pi hs), h1, Kernel.prod_apply, Measure.prod_prod, likM_pi G θ M, Measure.pi_pi, Fin.prod_univ_succ]
    rfl

/-- Options that are named lists. -/
noncomputable def via (G : Mind Θ Z A Y) (g : E → A) : Mind Θ Z E Y where
  post := G.post
  post_markov := inferInstance
  lik e := G.lik (g e)
  lik_markov _ := inferInstance
  upd e := G.upd (g e)
  upd_meas e := G.upd_meas (g e)
  bayes z e F hF := G.bayes z (g e) F hF
end Cover.Mind

namespace Feature
open Gaussian Cover

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {T : ℕ} [NeZero T] {x : A × Fin T → k → ℝ}
  {G : Setup S (A × Fin T) k m} (hx : ∀ s a, G.φ s a = x a)

/-- Behaviour `a` for a whole episode: at step `h` it shows the outcome of features `x (a, h)`. -/
noncomputable def path (G : Setup S (A × Fin T) k m) (hx : ∀ s a, G.φ s a = x a) : Mind (m → k → ℝ) (Mem S k m) A (Fin T → m → ℝ) :=
  ((mind G x hx).lists T).via fun a h => (a, h)

lemma path_lik (a : A) (W : m → k → ℝ) : (path G hx).lik a W = Measure.pi fun h => show' G x (a, h) W := (mind G x hx).likM_pi W T _

/-- `T` lists of `M` episodes, one list per step. -/
noncomputable def lots (G : Setup S (A × Fin T) k m) (hx : ∀ s a, G.φ s a = x a) (M : ℕ) : Mind (m → k → ℝ) (Mem S k m) (Fin T → Fin M → A) (Fin T → Fin M → Fin T → m → ℝ) :=
  ((path G hx).lists M).lists T

lemma lots_lik {M : ℕ} (e : Fin T → Fin M → A) (W : m → k → ℝ) :
    (lots G hx M).lik e W = Measure.pi fun h => Measure.pi fun i => Measure.pi fun h' => show' G x (e h i, h') W := by
  refine ((path G hx).lists M).likM_pi W T e |>.trans ?_
  refine congrArg Measure.pi (funext fun h => ((path G hx).likM_pi W M (e h)).trans ?_)
  exact congrArg Measure.pi (funext fun i => path_lik hx (e h i) W)

/-- A weighted sum of tries plus noise has the law of a try with the summed features. -/
lemma mimic {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {x : A → k → ℝ} {G : Setup S A k m}
    (hx : ∀ s a, G.φ s a = x a) {M : ℕ} (e : Fin M → A) (b : A) (c : Fin M → ℝ) (hb : x b = ∑ n, c n • x (e n)) (hc : ∑ n, c n ^ 2 ≤ 1) (W : m → k → ℝ) {h : (m → ℝ) → ℝ≥0∞}
    (hh : Measurable h) : ∫⁻ y, ∫⁻ w, h (fun j => 1 * (∑ n, c n * y n j) + w j) ∂norm (0 : m → ℝ) ((1 - ∑ n, sq (c n)) * G.v.toNNReal) ∂(mind G x hx).likM M e W =
      ∫⁻ y, h y ∂show' G x b W := by
  have hs : ∑ n, sq (c n) ≤ 1 := by rw [← NNReal.coe_le_coe]; push_cast; exact hc
  have m2 : Measurable fun q : (m → ℝ) × (m → ℝ) => (fun j => 1 * q.1 j + q.2 j : m → ℝ) := by fun_prop
  have m4 : Measurable fun u : m → ℝ => ∫⁻ w, h (fun j => 1 * u j + w j) ∂norm (0 : m → ℝ) ((1 - ∑ n, sq (c n)) * G.v.toNNReal) := Measurable.lintegral_prod_right' (hh.comp m2)
  change ∫⁻ y, (fun u : m → ℝ => ∫⁻ w, h (fun j => 1 * u j + w j) ∂norm (0 : m → ℝ) _) (fun j => ∑ n, c n * y n j) ∂(mind G x hx).likM M e W = _
  rw [comb hx W M e c m4, norm_add _ _ _ _ _ hh, show_eq]
  congr 2
  · funext j
    rw [hb, sum_dotProduct]; simp [smul_dotProduct]
  · have h1 : sq 1 = 1 := NNReal.coe_injective (by change (1 : ℝ) ^ 2 = 1; norm_num)
    rw [h1, one_mul, ← add_mul, add_tsub_cancel_of_le hs, one_mul]

/-- If for each step `h` the features of `b` at `h` are a weighted sum of those at `h` in list `h`, with squared weights adding up to at most 1, then the lists cover the whole episode of `b`. -/
lemma lots_cover {M : ℕ} (e : Fin T → Fin M → A) (b : A) (c : Fin T → Fin M → ℝ) (hb : ∀ h, x (b, h) = ∑ n, c h n • x (e h n, h)) (hc : ∀ h, ∑ n, c h n ^ 2 ≤ 1) :
    Covers (lots G hx M) (path G hx).lik e b := by
  let τ : Fin T → ℝ≥0 := fun h => (1 - ∑ n, sq (c h n)) * G.v.toNNReal
  let Q : Fin T → Measure (m → ℝ) := fun h => norm (0 : m → ℝ) (τ h)
  let f : Fin T → (Fin M → Fin T → m → ℝ) × (m → ℝ) → m → ℝ := fun h q j => 1 * (∑ n, c h n * q.1 n h j) + q.2 j
  have mf : ∀ h, Measurable (f h) := fun h => by dsimp only [f]; fun_prop
  let F : (Fin T → Fin M → Fin T → m → ℝ) × (Fin T → m → ℝ) → Fin T → m → ℝ := fun q h => f h (q.1 h, q.2 h)
  have mF : Measurable F := measurable_pi_iff.2 fun h => (mf h).comp (by fun_prop)
  let κ : Kernel (Fin T → Fin M → Fin T → m → ℝ) (Fin T → m → ℝ) := (Kernel.id ×ₖ Kernel.const _ (Measure.pi Q)).map F
  refine ⟨κ, Kernel.IsMarkovKernel.map _ mF, fun W => ?_⟩
  let P : Fin T → Measure (Fin M → Fin T → m → ℝ) := fun h => Measure.pi fun i => Measure.pi fun h' => show' G x (e h i, h') W
  have step : ∀ h, ((P h).prod (Q h)).map (f h) = show' G x (b, h) W := fun h => by
    refine Measure.ext_of_lintegral _ fun g hg => ?_
    have m1 : Measurable fun (y : Fin M → Fin T → m → ℝ) i => y i h := by fun_prop
    have e1 : (P h).map (fun y i => y i h) = (mind G x hx).likM M (fun i => (e h i, h)) W := by
      rw [(mind G x hx).likM_pi, Measure.pi_map_pi (f := fun _ (y : Fin T → m → ℝ) => y h) fun i => (measurable_pi_apply h).aemeasurable]
      exact congrArg Measure.pi (funext fun i => (measurePreserving_eval (fun h' => show' G x (e h i, h') W) h).map_eq)
    have m2 : Measurable fun y : Fin M → m → ℝ => ∫⁻ w, g (fun j => 1 * (∑ n, c h n * y n j) + w j) ∂Q h :=
      Measurable.lintegral_prod_right' (f := fun q : (Fin M → m → ℝ) × (m → ℝ) => g fun j => 1 * (∑ n, c h n * q.1 n j) + q.2 j) (hg.comp (by fun_prop))
    rw [lintegral_map hg (mf h), lintegral_prod (fun q => g (f h q)) (hg.comp (mf h)).aemeasurable, ← mimic hx (fun i => (e h i, h)) (b, h) (c h) (hb h) (hc h) W hg, ← e1, lintegral_map m2 m1]
  have e2 : ((Measure.pi P).prod (Measure.pi Q)).map F = Measure.pi fun h => show' G x (b, h) W := by
    rw [← (measurePreserving_arrowProdEquivProdArrow (Fin M → Fin T → m → ℝ) (m → ℝ) (Fin T) P Q).map_eq, Measure.map_map mF (MeasurableEquiv.measurable _)]
    haveI : ∀ h, SigmaFinite (((P h).prod (Q h)).map (f h)) := fun h => by rw [step]; infer_instance
    rw [← funext step]
    exact Measure.pi_map_pi (f := f) fun h => (mf h).aemeasurable
  refine Measure.ext_of_lintegral _ fun g hg => ?_
  rw [Measure.lintegral_bind κ.aemeasurable hg.aemeasurable, path_lik, ← e2, lintegral_map hg mF, lintegral_prod (fun q => g (F q)) (hg.comp mF).aemeasurable, lots_lik]
  refine lintegral_congr fun y => ?_
  rw [Kernel.lintegral_map _ mF _ hg, Kernel.lintegral_prod _ _ _ (g := fun q => g (F q)) (hg.comp mF), Kernel.const_apply, Kernel.id_apply]
  exact lintegral_dirac' y (f := fun y' => ∫⁻ w, g (F (y', w)) ∂Measure.pi Q) (Measurable.lintegral_prod_right' (f := fun q => g (F q)) (hg.comp mF))

/-- Loss of all these episodes. -/
noncomputable def total (cost : A → (m → k → ℝ) → ℝ≥0∞) {M : ℕ} (e : Fin T → Fin M → A) (W : m → k → ℝ) : ℝ≥0∞ := ∑ h, ∑ i, cost (e h i) W

/-- **Episodes of `T` steps with known moves and `d` features.** Any number of behaviours. For each set of them there are `T` lists of `d * d` members, chosen from the features alone, such that
this rule loses at most `4 T d² (⌈log₂ N⌉ + 1)` times what any other agent loses: draw a level `i` with chance proportional to `1 / 2 ^ i`, take the behaviours with predicted loss at
most `2 ^ i` times the least, play all episodes on their lists, update the memory. The left side counts `N` draws, the right side `N` episodes. -/
theorem path_ratio (x : A × Fin T → k → ℝ) : ∃ o : Finset A → Fin T → Fin (Fintype.card k * Fintype.card k) → A, (∀ B : Finset A, B.Nonempty → ∀ h i, o B h i ∈ B) ∧
    ∀ {S m : Type} [MeasurableSpace S] [Fintype m] [DecidableEq m] (G : Setup S (A × Fin T) k m) (hx : ∀ s a, G.φ s a = x a) (cost : A → (m → k → ℝ) → ℝ≥0∞) (_ : ∀ a, Measurable (cost a))
      (N : ℕ) (_ : N ≠ 0) {K : Type} [MeasurableSpace K] (R : Rival A (Fin T → m → ℝ) K) (κ : K) (z : Mem S k m),
      (lots G hx _).ruleLoss (total cost) (levelRule (lots G hx _) cost o (Nat.clog 2 N)) N z ≤
        4 * (T * (Fintype.card k : ℝ≥0∞) ^ 2) * (Nat.clog 2 N + 1 : ℕ) * ∫⁻ W, R.loss (path G hx).lik cost N κ W ∂(model G).postK z := by
  have hd : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  have h1 : ∀ (B : Finset A) (h : Fin T), ∃ f : Fin (Fintype.card k) → A, B.Nonempty → (∀ i, f i ∈ B) ∧
      ∀ b ∈ B, ∃ c : Fin (Fintype.card k) → ℝ, (∀ i, |c i| ≤ 1) ∧ x (b, h) = ∑ i, c i • x (f i, h) := fun B h => by
    by_cases hB : B.Nonempty
    · obtain ⟨f, hf⟩ := exists_span (fun a => x (a, h)) B hB; exact ⟨f, fun _ => hf⟩
    · exact ⟨fun _ => Classical.arbitrary A, fun h => absurd h hB⟩
  choose f hf using h1
  refine ⟨fun B h n => f B h (finProdFinEquiv.symm n).1, fun B hB h i => (hf B h hB).1 _, fun {S m} _ _ _ G hx cost hcost N hN {K} _ R κ z => ?_⟩
  refine levels_ratio (G := lots G hx _) (lik := (path G hx).lik) (costE := total cost) (cost := cost) (D := T * (Fintype.card k : ℝ≥0∞) ^ 2)
    hcost (fun e => Finset.measurable_sum _ fun h _ => Finset.measurable_sum _ fun i _ => hcost _) _ (fun B b hb => ?_) (fun B z t hB ht => ?_) (Nat.le_pow_clog one_lt_two N) hN z κ
  · choose c hc e using fun h => (hf B h ⟨b, hb⟩).2 b hb
    refine lots_cover hx _ b (fun h n => c h (finProdFinEquiv.symm n).1 / Fintype.card k) (fun h => ?_) fun h => ?_
    · rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type, e h]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [Equiv.symm_apply_apply, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      rw [← Nat.cast_smul_eq_nsmul ℝ, smul_smul, mul_div_cancel₀ _ hd.ne']
    · rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
      simp only [Equiv.symm_apply_apply, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, div_pow]
      have h2 : ∀ i, (Fintype.card k : ℝ) * (c h i ^ 2 / (Fintype.card k : ℝ) ^ 2) ≤ (Fintype.card k : ℝ)⁻¹ := fun i => by
        have h3 : c h i ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one _).2 (hc h i)
        calc _ = c h i ^ 2 * (Fintype.card k : ℝ)⁻¹ := by field_simp
          _ ≤ _ := mul_le_of_le_one_left (inv_nonneg.2 hd.le) h3
      refine (Finset.sum_le_sum fun i _ => h2 i).trans (le_of_eq ?_)
      simp [hd.ne']
  · have e : (lots G hx (Fintype.card k * Fintype.card k)).think (total cost fun h (n : Fin (Fintype.card k * Fintype.card k)) => f B h (finProdFinEquiv.symm n).1) z =
        ∑ h : Fin T, ∑ n : Fin (Fintype.card k * Fintype.card k), (path G hx).think (cost (f B h (finProdFinEquiv.symm n).1)) z := by
      refine (lintegral_finsetSum _ fun h _ => Finset.measurable_sum _ fun n _ => hcost _).trans (Finset.sum_congr rfl fun h _ => ?_)
      exact lintegral_finsetSum _ fun n _ => hcost _
    rw [e]
    refine (Finset.sum_le_card_nsmul _ _ (Fintype.card k ^ 2 * t) fun h _ => (Finset.sum_le_card_nsmul _ _ t fun n _ => ht _ ((hf B h hB).1 _)).trans (le_of_eq ?_)).trans (le_of_eq ?_)
    · rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; push_cast; ring
    · rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

/-- The same factor when both play `N T d²` episodes. -/
theorem path_ratio_episodes (x : A × Fin T → k → ℝ) : ∃ o : Finset A → Fin T → Fin (Fintype.card k * Fintype.card k) → A, (∀ B : Finset A, B.Nonempty → ∀ h i, o B h i ∈ B) ∧
    ∀ {S m : Type} [MeasurableSpace S] [Fintype m] [DecidableEq m] (G : Setup S (A × Fin T) k m) (hx : ∀ s a, G.φ s a = x a) (cost : A → (m → k → ℝ) → ℝ≥0∞) (_ : ∀ a, Measurable (cost a))
      (N : ℕ) (_ : N ≠ 0) {K : Type} [MeasurableSpace K] (R : Rival A (Fin T → m → ℝ) K) (κ : K) (z : Mem S k m),
      (lots G hx _).ruleLoss (total cost) (levelRule (lots G hx _) cost o (Nat.clog 2 N)) N z ≤
        4 * (T * (Fintype.card k : ℝ≥0∞) ^ 2) * (Nat.clog 2 N + 1 : ℕ) *
          ∫⁻ W, R.loss (path G hx).lik cost (N * (T * (Fintype.card k * Fintype.card k))) κ W ∂(model G).postK z := by
  obtain ⟨o, ho, h⟩ := path_ratio x
  refine ⟨o, ho, fun {S m} _ _ _ G hx cost hcost N hN {K} _ R κ z => (h G hx cost hcost N hN R κ z).trans (mul_le_mul_right (lintegral_mono fun W => ?_) _)⟩
  exact monotone_nat_of_le_succ (fun n => rival_mono W n κ) (Nat.le_mul_of_pos_right _ (Nat.mul_pos (NeZero.pos T) (Nat.mul_pos Fintype.card_pos Fintype.card_pos)))

end Feature
end Bamdp

#print axioms Bamdp.Feature.path_ratio_episodes
#print axioms Bamdp.Feature.path_ratio
