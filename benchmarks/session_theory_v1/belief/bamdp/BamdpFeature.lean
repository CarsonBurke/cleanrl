import BamdpCover
import BamdpShare

/-!
# A factor in the number of features, not of behaviours

World: `y = W x(a) + noise`, `W` with independent Gaussian rows that share one covariance as in `BamdpGauss`, features `x(a)` in `d` dimensions, the same in every state. Loss is reward lost against knowing `W`.

`feature_ratio`: the level rule of `BamdpCover` loses at most `4 d² (⌈log₂ N⌉ + 1)` times what any other agent loses, for every prior mean, positive definite covariance, noise level
and number of behaviours. The option for a set of behaviours is `d` of its members, each tried `d` times.

Why that covers the set. `exists_span`: some `d` members have every member as a weighted sum with weights in [-1, 1] (take the ones of largest volume). Average the `d` tries of each,
add up with those weights: the mean is that of the member, the variance at most `d · 1/d` of one try. Add noise to make it equal (`covers_of`).

What it does not say.
* The left side is the loss of `N` draws of the rule, so of `N d²` tries, against `N` tries of the other agent. `feature_ratio_tries` gives both `N d²` tries, with the same factor.
* The rule commits to its `d²` tries before the first outcome, and it needs `N`, to within a factor 2, to set the number of levels.
* Finitely many behaviours. The factor does not depend on how many, so a fine grid costs nothing in the factor, but the case of infinitely many is not proved here.
* The lists `o` depend on the features alone. Finding them is a search over subsets here.
* `d²` and the logarithm come from the proof. No lower bound in `d` is shown.
* One decision per episode. A rule for episodes with features instead of states is not covered.

Largest-volume subsets that span with weights in [-1, 1] are known as barycentric spanners (Awerbuch and Kleinberg, 2004).
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal ProbabilityTheory
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Feature

/-! ### A few behaviours span the others -/

section Span
variable {k A : Type*} [Fintype k] [DecidableEq A] (x : A → k → ℝ)

open Module in
/-- Among any set `S` of behaviours there are `r` whose features give those of every other member with weights in `[-1, 1]`, `r` at most the number of features. -/
lemma exists_span_small (S : Finset A) : ∃ (r : ℕ) (_ : r ≤ Fintype.card k) (f : Fin r → S), ∀ b ∈ S, ∃ c : Fin r → ℝ, (∀ i, |c i| ≤ 1) ∧ x b = ∑ i, c i • x (f i) := by
  classical
  set s : Set (k → ℝ) := x '' S
  set V := Submodule.span ℝ s
  have hr : finrank ℝ V ≤ Fintype.card k := (Submodule.finrank_le V).trans (by simp)
  obtain ⟨f, hf, -, hfi⟩ := Submodule.exists_fun_fin_finrank_span_eq ℝ s
  let v : (Fin (finrank ℝ V) → S) → Fin (finrank ℝ V) → V := fun t i => ⟨x (t i), Submodule.subset_span ⟨t i, (t i).2, rfl⟩⟩
  let bas := finBasis ℝ V
  choose a ha hax using hf
  let t0 : Fin (finrank ℝ V) → S := fun i => ⟨a i, ha i⟩
  have hv0 : LinearIndependent ℝ (v t0) := by
    refine LinearIndependent.of_comp V.subtype ?_
    convert hfi using 1; funext i; exact hax i
  have h0 : bas.det (v t0) ≠ 0 := ((Module.Basis.is_basis_iff_det bas).1 ⟨hv0, hv0.span_eq_top_of_card_eq_finrank' (by simp)⟩).ne_zero
  haveI : Nonempty (Fin (finrank ℝ V) → S) := ⟨t0⟩
  obtain ⟨t, ht⟩ := Finite.exists_max fun t => |bas.det (v t)|
  have htn : bas.det (v t) ≠ 0 := fun h => h0 (abs_eq_zero.1 (le_antisymm ((ht t0).trans (by simp [h])) (abs_nonneg _)))
  obtain ⟨hli, hsp⟩ := (Module.Basis.is_basis_iff_det bas).2 (isUnit_iff_ne_zero.2 htn)
  let B := Module.Basis.mk hli hsp.ge
  refine ⟨_, hr, t, fun b hb => ⟨fun i => B.repr ⟨x b, Submodule.subset_span ⟨b, hb, rfl⟩⟩ i, fun i => ?_, ?_⟩⟩
  · set w : V := ⟨x b, Submodule.subset_span ⟨b, hb, rfl⟩⟩
    have e : bas.det (v (Function.update t i ⟨b, hb⟩)) = B.repr w i * bas.det (v t) := by
      have e1 : v (Function.update t i ⟨b, hb⟩) = Function.update (v t) i w := by
        funext j; by_cases hj : j = i
        · subst hj; simp [v, w]
        · simp [v, Function.update_of_ne hj]
      let φ := bas.det.toMultilinearMap.toLinearMap (v t) i
      have e2 : ∀ u, φ u = bas.det (Function.update (v t) i u) := fun u => rfl
      rw [e1, ← e2]
      conv_lhs => rw [← B.sum_repr w]
      rw [map_sum, Finset.sum_eq_single i]
      · rw [map_smul, smul_eq_mul, e2, Module.Basis.mk_apply, Function.update_eq_self]
      · intro j _ hj
        rw [map_smul, e2, Module.Basis.mk_apply, bas.det.map_update_self (v t) hj.symm, smul_zero]
      · simp
    have h1 := ht (Function.update t i ⟨b, hb⟩)
    simp only [e, abs_mul] at h1
    exact le_of_mul_le_mul_right (by rwa [one_mul]) (abs_pos.2 htn)
  · have h := congrArg V.subtype (B.sum_repr ⟨x b, Submodule.subset_span ⟨b, hb, rfl⟩⟩)
    rw [map_sum] at h
    refine h.symm.trans (Finset.sum_congr rfl fun i _ => ?_)
    rw [map_smul, Module.Basis.mk_apply]; rfl

/-- The same with exactly as many as there are features, repeating one where there are fewer. -/
lemma exists_span (S : Finset A) (hS : S.Nonempty) : ∃ f : Fin (Fintype.card k) → A, (∀ i, f i ∈ S) ∧ ∀ b ∈ S, ∃ c : Fin (Fintype.card k) → ℝ,
    (∀ i, |c i| ≤ 1) ∧ x b = ∑ i, c i • x (f i) := by
  obtain ⟨r, hr, f, hf⟩ := exists_span_small x S
  obtain ⟨a, ha⟩ := hS
  refine ⟨fun i => if h : (i : ℕ) < r then f ⟨i, h⟩ else a, fun i => ?_, fun b hb => ?_⟩
  · dsimp only; split_ifs; exacts [(f _).2, ha]
  · obtain ⟨c, hc, e⟩ := hf b hb
    refine ⟨fun i => if h : (i : ℕ) < r then c ⟨i, h⟩ else 0, fun i => ?_, ?_⟩
    · dsimp only; split_ifs; exacts [hc _, by simp]
    · let H : ℕ → k → ℝ := fun n => if h : n < r then c ⟨n, h⟩ • x (f ⟨n, h⟩) else 0
      have e1 : ∀ i : Fin (Fintype.card k), (if h : (i : ℕ) < r then c ⟨i, h⟩ else 0) • x (if h : (i : ℕ) < r then f ⟨i, h⟩ else a) = H i := fun i => by
        dsimp only [H]; split_ifs <;> simp
      rw [Finset.sum_congr rfl fun i _ => e1 i, Fin.sum_univ_eq_sum_range H, ← Finset.sum_subset (Finset.range_mono hr), ← Fin.sum_univ_eq_sum_range H, e]
      · exact Finset.sum_congr rfl fun i _ => by simp [H]
      · intro n _ hn; simp [H, Finset.mem_range.not.1 hn]
end Span

/-! ### Normal outcomes -/

section Normal
variable {m : Type*} [Fintype m]

/-- Independent normal coordinates with means `μ j` and variance `s`. -/
noncomputable def norm (μ : m → ℝ) (s : ℝ≥0) : Measure (m → ℝ) := Measure.pi fun j => gaussianReal (μ j) s
instance (μ : m → ℝ) (s : ℝ≥0) : IsProbabilityMeasure (norm μ s) := by unfold norm; infer_instance

def sq (c : ℝ) : ℝ≥0 := ⟨c ^ 2, sq_nonneg c⟩

lemma norm_add (c : ℝ) (μ μ' : m → ℝ) (s s' : ℝ≥0) {h : (m → ℝ) → ℝ≥0∞} (hh : Measurable h) :
    ∫⁻ u, ∫⁻ w, h (fun j => c * u j + w j) ∂norm μ' s' ∂norm μ s = ∫⁻ y, h y ∂norm (fun j => c * μ j + μ' j) (sq c * s + s') := by
  have e1 : ∀ j, ((gaussianReal (μ j) s).prod (gaussianReal (μ' j) s')).map (fun q => c * q.1 + q.2) = gaussianReal (c * μ j + μ' j) (sq c * s + s') := fun j => by
    rw [← gaussianReal_conv_gaussianReal]
    have h1 := gaussianReal_map_const_mul (μ := μ j) (v := s) c
    change _ = _ ∗ _
    rw [show gaussianReal (c * μ j) (sq c * s) = (gaussianReal (μ j) s).map (c * ·) from h1.symm, Measure.conv]
    have h2 := Measure.map_prod_map (gaussianReal (μ j) s) (gaussianReal (μ' j) s') (measurable_const_mul c) measurable_id
    rw [Measure.map_id] at h2
    rw [h2, Measure.map_map (by fun_prop) (by fun_prop)]; rfl
  have m1 : Measurable fun (p : m → ℝ × ℝ) j => c * (p j).1 + (p j).2 := by fun_prop
  have e2 : (Measure.pi fun j => (gaussianReal (μ j) s).prod (gaussianReal (μ' j) s')).map (fun p j => c * (p j).1 + (p j).2) = norm (fun j => c * μ j + μ' j) (sq c * s + s') := by
    rw [norm, ← funext e1]
    haveI : ∀ j, SigmaFinite (((gaussianReal (μ j) s).prod (gaussianReal (μ' j) s')).map (fun q => c * q.1 + q.2)) := fun j => by rw [e1]; infer_instance
    exact Measure.pi_map_pi (f := fun _ (q : ℝ × ℝ) => c * q.1 + q.2) fun j => by fun_prop
  have e3 := (measurePreserving_arrowProdEquivProdArrow ℝ ℝ m (fun j => gaussianReal (μ j) s) fun j => gaussianReal (μ' j) s').map_eq
  have m2 : Measurable fun q : (m → ℝ) × (m → ℝ) => h fun j => c * q.1 j + q.2 j := hh.comp (by fun_prop)
  rw [← e2, lintegral_map hh m1, norm, norm, ← lintegral_prod (f := fun q : (m → ℝ) × (m → ℝ) => h fun j => c * q.1 j + q.2 j) m2.aemeasurable, ← e3,
    lintegral_map m2 (MeasurableEquiv.measurable _)]
  rfl

/-- Independent normal densities multiply. -/
lemma norm_density (μ : m → ℝ) {v : ℝ} (hv : 0 < v) :
    (volume : Measure (m → ℝ)).withDensity (fun y => ENNReal.ofReal (∏ j, Belief.normal (μ j) v (y j))) = norm μ v.toNNReal := by
  have hv' : v.toNNReal ≠ 0 := by simpa using hv
  refine (Measure.pi_eq fun s hs => ?_).symm
  have mn : ∀ j, Integrable ((s j).indicator (gaussianPDFReal (μ j) v.toNNReal)) := fun j => (integrable_gaussianPDFReal _ _).indicator (hs j)
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs), ← lintegral_indicator (MeasurableSet.univ_pi hs)]
  have e : ∀ y : m → ℝ, (Set.univ.pi s).indicator (fun y => ENNReal.ofReal (∏ j, Belief.normal (μ j) v (y j))) y = ENNReal.ofReal (∏ j, (s j).indicator (gaussianPDFReal (μ j) v.toNNReal) (y j)) := fun y => by
    by_cases hy : y ∈ Set.univ.pi s
    · rw [Set.indicator_of_mem hy]
      congr 1; exact Finset.prod_congr rfl fun j _ => by rw [Set.indicator_of_mem (hy j trivial), Gaussian.normal_eq _ hv]
    · rw [Set.indicator_of_notMem hy]
      obtain ⟨j, hj⟩ : ∃ j, y j ∉ s j := by simpa [Set.mem_pi] using hy
      rw [Finset.prod_eq_zero (Finset.mem_univ j) (Set.indicator_of_notMem hj _), ENNReal.ofReal_zero]
  have h0 : ∀ j u, 0 ≤ (s j).indicator (gaussianPDFReal (μ j) v.toNNReal) u := fun j u => Set.indicator_nonneg (fun u _ => gaussianPDFReal_nonneg _ _ u) u
  rw [lintegral_congr e, volume_pi, ← ofReal_integral_eq_lintegral_ofReal (Integrable.fintype_prod mn) (Filter.Eventually.of_forall fun y => Finset.prod_nonneg fun j _ => h0 j _),
    integral_fintype_prod_eq_prod, ENNReal.ofReal_prod_of_nonneg fun j _ => integral_nonneg (h0 j)]
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [gaussianReal_apply_eq_integral _ hv', integral_indicator (hs j)]

end Normal

/-! ### The linear Gaussian memory -/

open Gaussian Cover

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]
  {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] [DecidableEq A] {x : A → k → ℝ} {j0 : m}
  {G : Setup S A k m}

/-- Pay weights `W`. Behaviour `a` shows `x a ⬝ᵥ W j` plus normal noise in each coordinate `j`. -/
noncomputable def show' (G : Setup S A k m) (x : A → k → ℝ) (a : A) : Kernel (m → k → ℝ) (m → ℝ) := densKer volume fun W y => Belief.lik G.v (x a) W y

lemma lik_meas (v : ℝ) (φ : k → ℝ) : Measurable fun p : (m → k → ℝ) × (m → ℝ) => Belief.lik v φ p.1 p.2 :=
  Finset.measurable_prod _ fun j _ => meas_normal (meas_dot measurable_const ((measurable_pi_apply j).comp measurable_fst)) measurable_const ((measurable_pi_apply j).comp measurable_snd)

lemma show_eq (a : A) (W : m → k → ℝ) : show' G x a W = norm (fun j => x a ⬝ᵥ W j) G.v.toNNReal := by
  rw [show', densKer_apply (lik_meas _ _), ← norm_density _ G.v_pos]; rfl

instance (a : A) : IsMarkovKernel (show' G x a) := ⟨fun W => by rw [show_eq]; infer_instance⟩

/-- The memory of mean and covariance, as an instance of the general one. -/
noncomputable def mind (G : Setup S A k m) (x : A → k → ℝ) (hx : ∀ s a, G.φ s a = x a) : Mind (m → k → ℝ) (Mem S k m) A (m → ℝ) where
  post := (model G).postK
  post_markov := inferInstance
  lik := show' G x
  lik_markov := inferInstance
  upd a q := (model G).upd q.1 a q.2
  upd_meas a := (model G).upd_meas.comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  bayes z a F hF := by
    have hl : ∀ s W y, (model G).lik W s a y = Belief.lik G.v (x a) W y := fun s W y => by change Belief.lik G.v (G.φ s a) W y = _; rw [hx]
    have hp : ∀ z, ∀ {f : (m → k → ℝ) → ℝ≥0∞}, Measurable f → ∫⁻ W, f W ∂(model G).postK z = ∫⁻ W, ENNReal.ofReal ((model G).belief z W) * f W := fun z f hf =>
      lintegral_densKer (model G).belief_meas z hf
    have key : ∀ {F : (m → k → ℝ) × (m → ℝ) → ℝ≥0∞}, Measurable F → ∫⁻ W, ∫⁻ y, F (W, y) ∂show' G x a W ∂(model G).postK z =
        ∫⁻ y, ENNReal.ofReal ((model G).pred z a y) * ∫⁻ W, F (W, y) ∂(model G).postK ((model G).upd z a y) := fun {F} hF => by
      rw [hp z (Measurable.lintegral_kernel_prod_right (κ := show' G x a) (f := fun W y => F (W, y)) hF)]
      have h := bayes_density (model G) z a (H := fun W y => F (W, y)) hF
      simp only [hl] at h
      have m1 : ∀ W, Measurable fun y => F (W, y) := fun W => hF.comp (measurable_const.prodMk measurable_id)
      have m2 : ∀ y, Measurable fun W => F (W, y) := fun y => hF.comp (measurable_id.prodMk measurable_const)
      calc _ = _ := lintegral_congr fun W => by rw [show', lintegral_densKer (lik_meas _ _) W (m1 W)]
        _ = _ := h
        _ = _ := lintegral_congr fun y => by rw [hp _ (m2 y)]
    have mH : Measurable fun y => ∫⁻ W, F (W, y) ∂(model G).postK ((model G).upd z a y) :=
      Measurable.lintegral_kernel_prod_right (κ := (model G).postK.comap _ ((model G).upd_meas' z a)) (f := fun y W => F (W, y)) (hF.comp measurable_swap)
    rw [key hF, Kernel.lintegral_comp _ _ _ mH, key (F := fun q => ∫⁻ W, F (W, q.2) ∂(model G).postK ((model G).upd z a q.2)) (mH.comp measurable_snd)]
    refine lintegral_congr fun y => ?_
    simp

variable (hx : ∀ s a, G.φ s a = x a)

/-- A weighted sum of the outcomes of a list of tries is normal. -/
lemma comb (W : m → k → ℝ) : ∀ (M : ℕ) (e : Fin M → A) (c : Fin M → ℝ) {h : (m → ℝ) → ℝ≥0∞}, Measurable h →
    ∫⁻ y, h (fun j => ∑ n, c n * y n j) ∂(mind G x hx).likM M e W = ∫⁻ y, h y ∂norm (fun j => ∑ n, c n * (x (e n) ⬝ᵥ W j)) ((∑ n, sq (c n)) * G.v.toNNReal) := by
  intro M
  induction M with
  | zero =>
    intro e c h hh
    have e1 : norm (fun j : m => ∑ n : Fin 0, c n * (x (e n) ⬝ᵥ W j)) ((∑ n : Fin 0, sq (c n)) * G.v.toNNReal) = Measure.dirac fun _ => 0 := by
      simp only [Finset.univ_eq_empty, Finset.sum_empty, zero_mul, norm, gaussianReal_zero_var]
      refine Measure.pi_eq fun s hs => ?_
      rw [Measure.dirac_apply' _ (MeasurableSet.univ_pi hs)]
      by_cases h0 : ∀ j, (0 : ℝ) ∈ s j
      · simp [Set.indicator, Set.mem_pi, h0]
      · push Not at h0
        obtain ⟨j, hj⟩ := h0
        rw [Set.indicator_of_notMem (fun h1 : (fun _ => (0 : ℝ)) ∈ Set.univ.pi s => hj (h1 j trivial)), Finset.prod_eq_zero (Finset.mem_univ j)]
        simp [hj]
    haveI := (mind G x hx).likM_markov 0 e
    rw [e1, lintegral_dirac' _ hh]; simp
  | succ M ih =>
    intro e c h hh
    have m1 : Measurable fun y : Fin (M + 1) → m → ℝ => h fun j => ∑ n, c n * y n j := hh.comp (by fun_prop)
    rw [(mind G x hx).likM_succ e W m1]
    simp only [Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ]
    have e1 : ∀ y : m → ℝ, ∫⁻ z, h (fun j => c 0 * y j + ∑ n : Fin M, c n.succ * z n j) ∂(mind G x hx).likM M (Fin.tail e) W =
        ∫⁻ z, h (fun j => c 0 * y j + z j) ∂norm (fun j => ∑ n : Fin M, c n.succ * (x (e n.succ) ⬝ᵥ W j)) ((∑ n : Fin M, sq (c n.succ)) * G.v.toNNReal) := fun y =>
      ih (Fin.tail e) (fun n => c n.succ) (h := fun z => h fun j => c 0 * y j + z j) (hh.comp (by fun_prop))
    simp only [e1]
    rw [show (mind G x hx).lik (e 0) W = _ from show_eq (e 0) W, norm_add _ _ _ _ _ hh, add_mul]

/-- A list covers `b` if the features of `b` are a weighted sum of those in the list and the squared weights add up to at most 1. -/
lemma covers_of {M : ℕ} (e : Fin M → A) (b : A) (c : Fin M → ℝ) (hb : x b = ∑ n, c n • x (e n)) (hc : ∑ n, c n ^ 2 ≤ 1) :
    Covers ((mind G x hx).lists M) (show' G x) e b := by
  have hs : ∑ n, sq (c n) ≤ 1 := by rw [← NNReal.coe_le_coe]; push_cast; exact hc
  set τ : ℝ≥0 := (1 - ∑ n, sq (c n)) * G.v.toNNReal
  have m1 : Measurable fun y : Fin M → m → ℝ => (fun j => ∑ n, c n * y n j : m → ℝ) := by fun_prop
  have m2 : Measurable fun q : (m → ℝ) × (m → ℝ) => (fun j => 1 * q.1 j + q.2 j : m → ℝ) := by fun_prop
  let κ : Kernel (Fin M → m → ℝ) (m → ℝ) := ((Kernel.deterministic _ m1) ×ₖ (Kernel.const _ (norm (0 : m → ℝ) τ))).map fun q => fun j => 1 * q.1 j + q.2 j
  have hκ : IsMarkovKernel κ := Kernel.IsMarkovKernel.map _ m2
  refine ⟨κ, hκ, fun W => Measure.ext_of_lintegral _ fun h hh => ?_⟩
  have m3 : Measurable fun q : (m → ℝ) × (m → ℝ) => h fun j => 1 * q.1 j + q.2 j := hh.comp m2
  have m4 : Measurable fun u : m → ℝ => ∫⁻ w, h (fun j => 1 * u j + w j) ∂norm (0 : m → ℝ) τ := Measurable.lintegral_prod_right' m3
  have e1 : ∀ y, ∫⁻ w, h w ∂κ y = ∫⁻ w, h (fun j => 1 * (∑ n, c n * y n j) + w j) ∂norm (0 : m → ℝ) τ := fun y => by
    rw [Kernel.lintegral_map _ m2 _ hh, Kernel.lintegral_prod _ _ _ m3, Kernel.deterministic_apply, Kernel.const_apply]
    exact lintegral_dirac' _ m4
  rw [Measure.lintegral_bind κ.aemeasurable hh.aemeasurable]
  simp only [e1]
  change ∫⁻ y, (fun u : m → ℝ => ∫⁻ w, h (fun j => 1 * u j + w j) ∂norm (0 : m → ℝ) τ) (fun j => ∑ n, c n * y n j) ∂(mind G x hx).likM M e W = _
  rw [comb hx W M e c m4, norm_add _ _ _ _ _ hh, show_eq]
  congr 2
  · funext j
    rw [hb, sum_dotProduct]; simp [smul_dotProduct]
  · have h1 : sq 1 = 1 := NNReal.coe_injective (by change (1 : ℝ) ^ 2 = 1; norm_num)
    rw [h1, one_mul, ← add_mul, add_tsub_cancel_of_le hs, one_mul]

/-- Loss of a list of tries: the losses of its members added up. -/
noncomputable def costs (x : A → k → ℝ) (j0 : m) {M : ℕ} (e : Fin M → A) (W : m → k → ℝ) : ℝ≥0∞ := ∑ n, short x j0 (e n) W

/-- `d` features, any number of behaviours. For each set of behaviours there is a list of `d * d` tries of members, such that the following rule loses at most
`4 d² (⌈log₂ N⌉ + 1)` times what any other agent loses, for every prior and noise level: draw a level `i` with chance proportional to `1 / 2 ^ i`, take the
behaviours with predicted loss at most `2 ^ i` times the least, make the tries on their list, update the memory. The left side counts the loss of `N` such
draws, so of `N d²` tries. The right side counts `N` tries. -/
theorem feature_ratio (x : A → k → ℝ) : ∃ o : Finset A → Fin (Fintype.card k * Fintype.card k) → A, (∀ B : Finset A, B.Nonempty → ∀ i, o B i ∈ B) ∧
    ∀ {S m : Type} [MeasurableSpace S] [Fintype m] [DecidableEq m] (G : Setup S A k m) (hx : ∀ s a, G.φ s a = x a) (j0 : m) (N : ℕ) (_ : N ≠ 0)
      {K : Type} [MeasurableSpace K] (R : Rival A (m → ℝ) K) (κ : K) (z : Mem S k m),
      ((mind G x hx).lists _).ruleLoss (costs x j0) (levelRule ((mind G x hx).lists _) (short x j0) o (Nat.clog 2 N)) N z ≤
        4 * (Fintype.card k : ℝ≥0∞) ^ 2 * (Nat.clog 2 N + 1 : ℕ) * ∫⁻ W, R.loss (show' G x) (short x j0) N κ W ∂(model G).postK z := by
  have hd : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  have h1 : ∀ B : Finset A, ∃ f : Fin (Fintype.card k) → A, B.Nonempty → (∀ i, f i ∈ B) ∧ ∀ b ∈ B, ∃ c : Fin (Fintype.card k) → ℝ, (∀ i, |c i| ≤ 1) ∧ x b = ∑ i, c i • x (f i) := fun B => by
    by_cases hB : B.Nonempty
    · obtain ⟨f, hf⟩ := exists_span x B hB; exact ⟨f, fun _ => hf⟩
    · exact ⟨fun _ => Classical.arbitrary A, fun h => absurd h hB⟩
  choose f hf using h1
  refine ⟨fun B n => f B (finProdFinEquiv.symm n).1, fun B hB i => (hf B hB).1 _, fun {S m} _ _ _ G hx j0 N hN {K} _ R κ z => ?_⟩
  refine levels_ratio (G := (mind G x hx).lists _) (lik := show' G x) (costE := costs x j0) (cost := short x j0) (D := (Fintype.card k : ℝ≥0∞) ^ 2)
    (fun b => short_meas b) (fun e => Finset.measurable_sum _ fun n _ => short_meas (e n)) _ (fun B b hb => ?_) (fun B z t hB ht => ?_) (Nat.le_pow_clog one_lt_two N) hN z κ
  · obtain ⟨c, hc, e⟩ := (hf B ⟨b, hb⟩).2 b hb
    refine covers_of hx _ b (fun n => c (finProdFinEquiv.symm n).1 / Fintype.card k) ?_ ?_
    · rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type, e]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [Equiv.symm_apply_apply, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      rw [← Nat.cast_smul_eq_nsmul ℝ, smul_smul, mul_div_cancel₀ _ hd.ne']
    · rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
      simp only [Equiv.symm_apply_apply, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, div_pow]
      have h2 : ∀ i, (Fintype.card k : ℝ) * (c i ^ 2 / (Fintype.card k : ℝ) ^ 2) ≤ (Fintype.card k : ℝ)⁻¹ := fun i => by
        have h3 : c i ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one _).2 (hc i)
        calc _ = c i ^ 2 * (Fintype.card k : ℝ)⁻¹ := by field_simp
          _ ≤ _ := mul_le_of_le_one_left (inv_nonneg.2 hd.le) h3
      refine (Finset.sum_le_sum fun i _ => h2 i).trans (le_of_eq ?_)
      simp [hd.ne']
  · have e : ((mind G x hx).lists (Fintype.card k * Fintype.card k)).think (costs x j0 fun n => f B (finProdFinEquiv.symm n).1) z =
        ∑ n : Fin (Fintype.card k * Fintype.card k), (mind G x hx).think (short x j0 (f B (finProdFinEquiv.symm n).1)) z := lintegral_finsetSum _ fun n _ => short_meas _
    rw [e]
    refine (Finset.sum_le_card_nsmul _ _ t fun n _ => ht _ ((hf B hB).1 _)).trans (le_of_eq ?_)
    rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; push_cast; ring

/-- The same factor when both make `N d²` tries. -/
theorem feature_ratio_tries (x : A → k → ℝ) : ∃ o : Finset A → Fin (Fintype.card k * Fintype.card k) → A, (∀ B : Finset A, B.Nonempty → ∀ i, o B i ∈ B) ∧
    ∀ {S m : Type} [MeasurableSpace S] [Fintype m] [DecidableEq m] (G : Setup S A k m) (hx : ∀ s a, G.φ s a = x a) (j0 : m) (N : ℕ) (_ : N ≠ 0)
      {K : Type} [MeasurableSpace K] (R : Rival A (m → ℝ) K) (κ : K) (z : Mem S k m),
      ((mind G x hx).lists _).ruleLoss (costs x j0) (levelRule ((mind G x hx).lists _) (short x j0) o (Nat.clog 2 N)) N z ≤
        4 * (Fintype.card k : ℝ≥0∞) ^ 2 * (Nat.clog 2 N + 1 : ℕ) * ∫⁻ W, R.loss (show' G x) (short x j0) (N * (Fintype.card k * Fintype.card k)) κ W ∂(model G).postK z := by
  obtain ⟨o, ho, h⟩ := feature_ratio x
  refine ⟨o, ho, fun {S m} _ _ _ G hx j0 N hN {K} _ R κ z => (h G hx j0 N hN R κ z).trans (mul_le_mul_right (lintegral_mono fun W => ?_) _)⟩
  exact monotone_nat_of_le_succ (fun n => rival_mono W n κ) (Nat.le_mul_of_pos_right _ (Nat.mul_pos Fintype.card_pos Fintype.card_pos))

end Feature
end Bamdp

#print axioms Bamdp.Feature.feature_ratio
#print axioms Bamdp.Feature.feature_ratio_tries
