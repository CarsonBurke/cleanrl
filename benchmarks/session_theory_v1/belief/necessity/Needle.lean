import Life
import Mathlib.LinearAlgebra.Matrix.HadamardMatrix
import Mathlib.Analysis.Real.Pi.Bounds

/-! # A memory without coverage must search for what it has not tried -/

open MeasureTheory ProbabilityTheory Finset
open scoped NNReal ENNReal

namespace Necessity

variable {A K M D : Type*}

/-! ### Pointwise: one policy cannot reach many hidden candidates quickly -/

section Count
variable [DecidableEq K]

/-- World `j` differs from the null world only on behaviours of class `j`. -/
def swap {β : Type*} (cls : A → Option K) (f0 f1 : A → β) (j : K) : A → β :=
  fun a => if cls a = some j then f1 a else f0 a

def swapT (cls : A → Option K) (Y0 Y1 : ℕ → A → ℝ) (j : K) : ℕ → A → ℝ := fun t => swap cls (Y0 t) (Y1 t) j

def found (π : Policy A) (Y : ℕ → A → ℝ) (cls : A → Option K) (j : K) (t : ℕ) : Prop :=
  ∃ s ≤ t, cls (act π Y s) = some j

lemma hist_swap (π : Policy A) (cls : A → Option K) (Y0 Y1 : ℕ → A → ℝ) (j : K) (t : ℕ)
    (h : ∀ s < t, cls (act π Y0 s) ≠ some j) : hist π (swapT cls Y0 Y1 j) t = hist π Y0 t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have e := ih fun s hs => h s (hs.trans (Nat.lt_succ_self t))
    have h' : cls (π t (hist π Y0 t)) ≠ some j := h t (Nat.lt_succ_self t)
    simp only [hist, e, swapT, swap, ite_eq_right h']

lemma found_null {π : Policy A} {cls : A → Option K} {Y0 Y1 : ℕ → A → ℝ} {j : K} {t : ℕ}
    (h : found π (swapT cls Y0 Y1 j) cls j t) : found π Y0 cls j t := by
  by_contra hn
  obtain ⟨s, hs, hj⟩ := h
  have hne : ∀ u ≤ t, cls (act π Y0 u) ≠ some j := fun u hu hc => hn ⟨u, hu, hc⟩
  have : act π (swapT cls Y0 Y1 j) s = act π Y0 s := by
    unfold act; rw [hist_swap π cls Y0 Y1 j s fun u hu => hne u (hu.le.trans hs)]
  exact hne s hs (this ▸ hj)

open Classical in
/-- If the memory takes at most `card M` values over the candidate histories, then after `t+1` steps at most
`card M * (t+1)` of them have been reached. -/
lemma card_found [Fintype K] [Fintype M] (mem : K → M) (π : M → Policy A) (cls : A → Option K) (Y0 Y1 : ℕ → A → ℝ)
    (t : ℕ) : #{j | found (π (mem j)) (swapT cls Y0 Y1 j) cls j t} ≤
      min (Fintype.card M * (t + 1)) (Fintype.card K) := by
  refine le_min ?_ (card_le_univ _)
  have hsub : (univ.filter fun j => found (π (mem j)) (swapT cls Y0 Y1 j) cls j t).image some ⊆
      (univ ×ˢ range (t + 1)).image fun p : M × ℕ => cls (act (π p.1) Y0 p.2) := by
    intro o ho
    obtain ⟨j, hj, rfl⟩ := mem_image.1 ho
    obtain ⟨s, hs, e⟩ := found_null (mem_filter.1 hj).2
    exact mem_image.2 ⟨(mem j, s), by simp; omega, e⟩
  calc _ = _ := (card_image_of_injective _ (Option.some_injective K)).symm
    _ ≤ _ := card_le_card hsub
    _ ≤ _ := card_image_le
    _ = _ := by simp

/-- Number of (candidate, step) pairs at which the hidden candidate can have been reached. -/
def reach (M K : Type*) [Fintype M] [Fintype K] (H : ℕ) : ℕ :=
  ∑ t ∈ range H, min (Fintype.card M * (t + 1)) (Fintype.card K)

lemma sum_earned_le [Fintype K] [Fintype M] (mem : K → M) (π : M → Policy A) (cls : A → Option K) (θ0 θ1 : A → ℝ)
    (Y0 Y1 : ℕ → A → ℝ) (H : ℕ) {G L : ℝ} (hG : 0 ≤ G) (hL : 0 ≤ L) (h1 : ∀ a, cls a ≠ none → θ1 a ≤ G)
    (h0 : ∀ a, θ0 a ≤ L) :
    ∑ j, earned (π (mem j)) (swap cls θ0 θ1 j) (swapT cls Y0 Y1 j) H ≤ G * reach M K H + Fintype.card K * (H * L) := by
  classical
  have step : ∀ j t, swap cls θ0 θ1 j (act (π (mem j)) (swapT cls Y0 Y1 j) t) ≤
      G * (if found (π (mem j)) (swapT cls Y0 Y1 j) cls j t then 1 else 0) + L := by
    intro j t
    by_cases h : cls (act (π (mem j)) (swapT cls Y0 Y1 j) t) = some j
    · have hf : found (π (mem j)) (swapT cls Y0 Y1 j) cls j t := ⟨t, le_rfl, h⟩
      simp only [swap, ite_eq_left h, ite_eq_left hf]
      linarith [h1 _ (by rw [h]; simp)]
    · simp only [swap, ite_eq_right h]
      have : 0 ≤ G * (if found (π (mem j)) (swapT cls Y0 Y1 j) cls j t then (1 : ℝ) else 0) := by positivity
      linarith [h0 (act (π (mem j)) (swapT cls Y0 Y1 j) t)]
  calc _ ≤ ∑ j, ∑ t ∈ range H, (G * (if found (π (mem j)) (swapT cls Y0 Y1 j) cls j t then 1 else 0) + L) :=
        sum_le_sum fun j _ => sum_le_sum fun t _ => step j t
    _ = G * ∑ t ∈ range H, (#{j | found (π (mem j)) (swapT cls Y0 Y1 j) cls j t} : ℝ) + Fintype.card K * (H * L) := by
        rw [sum_comm]; simp only [sum_add_distrib, ← mul_sum, sum_boole]; simp; ring
    _ ≤ _ := by
        have : ∑ t ∈ range H, (#{j | found (π (mem j)) (swapT cls Y0 Y1 j) cls j t} : ℝ) ≤ reach M K H := by
          unfold reach; push_cast
          exact sum_le_sum fun t _ => by exact_mod_cast card_found mem π cls Y0 Y1 t
        gcongr

end Count

/-! ### The family of beliefs -/

/-- Behaviour `a` pays `m a + s a * w (c a)`: it loads on one independent coordinate `c a` of the unknown. Coordinates
in `K` are the candidates, coordinates in `D` are anything else. Independent coordinates = eigenbasis of `P`. -/
structure Load (A K D : Type*) where
  c : A → K ⊕ D
  s : A → ℝ
  m : A → ℝ
  hs : ∀ a, |s a| ≤ 1
  hm : ∀ a j, c a = Sum.inl j → m a = 0

namespace Load
variable (l : Load A K D)

def val (w : K ⊕ D → ℝ) (a : A) : ℝ := l.m a + l.s a * w (l.c a)
def cls (a : A) : Option K := (l.c a).getLeft?

lemma cls_eq {a : A} {j : K} : l.cls a = some j ↔ l.c a = Sum.inl j := by
  unfold cls; exact Sum.getLeft?_eq_some_iff

lemma measurable_val : Measurable l.val := by
  refine Measurable.of_eval fun a => ?_
  unfold val; fun_prop

variable [Fintype K] [Fintype D] [DecidableEq K] [DecidableEq D]

/-- Belief about the coordinates after history `j`: coordinate `j` was never tried (variance `v1`), the rest have
variances `v0`. All means are zero. -/
noncomputable def coords (v0 : K ⊕ D → ℝ≥0) (v1 : ℝ≥0) (j : K) : Measure (K ⊕ D → ℝ) :=
  Measure.pi fun i => gaussianReal 0 (Function.update v0 (Sum.inl j) v1 i)

/-- The induced belief about what each behaviour pays. -/
noncomputable def belief (v0 : K ⊕ D → ℝ≥0) (v1 : ℝ≥0) (j : K) : Measure (A → ℝ) := (coords v0 v1 j).map l.val

instance (v0 : K ⊕ D → ℝ≥0) (v1 : ℝ≥0) (j : K) : IsProbabilityMeasure (coords v0 v1 j) := by
  unfold coords; infer_instance

end Load

/-- Redrawing one coordinate of a product measure. -/
lemma measurePreserving_update {ι : Type*} [Fintype ι] [DecidableEq ι] (μ : ι → Measure ℝ)
    [∀ i, IsProbabilityMeasure (μ i)] (ν : Measure ℝ) [IsProbabilityMeasure ν] (i : ι) :
    MeasurePreserving (fun p : ℝ × (ι → ℝ) => Function.update p.2 i p.1) (ν.prod (Measure.pi μ))
      (Measure.pi (Function.update μ i ν)) := by
  have hmeas : Measurable fun p : ℝ × (ι → ℝ) => Function.update p.2 i p.1 := by
    refine Measurable.of_eval fun k => ?_
    by_cases hk : k = i
    · subst hk; simpa using measurable_fst
    · simp only [Function.update_of_ne hk]; fun_prop
  have hp : ∀ k, IsProbabilityMeasure (Function.update μ i ν k) := by
    intro k; by_cases hk : k = i
    · subst hk; simpa
    · simpa [Function.update_of_ne hk] using inferInstanceAs (IsProbabilityMeasure (μ k))
  refine ⟨hmeas, (Measure.pi_eq fun s hs => ?_).symm⟩
  rw [Measure.map_apply hmeas (MeasurableSet.univ_pi hs)]
  have : (fun p : ℝ × (ι → ℝ) => Function.update p.2 i p.1) ⁻¹' (Set.univ.pi s) =
      s i ×ˢ Set.univ.pi (Function.update s i Set.univ) := by
    ext p
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, Set.mem_prod]
    constructor
    · intro h
      refine ⟨by simpa using h i, fun k => ?_⟩
      by_cases hk : k = i
      · subst hk; simp
      · simpa [Function.update_of_ne hk] using h k
    · rintro ⟨h1, h2⟩ k
      by_cases hk : k = i
      · subst hk; simpa using h1
      · simpa [Function.update_of_ne hk] using h2 k
  rw [this, Measure.prod_prod, Measure.pi_pi, ← mul_prod_erase univ _ (mem_univ i),
    ← mul_prod_erase univ (fun k => (Function.update μ i ν k) (s k)) (mem_univ i)]
  simp only [Function.update_self, measure_univ, one_mul]
  congr 1
  refine prod_congr rfl fun k hk => ?_
  rw [Function.update_of_ne (ne_of_mem_erase hk), Function.update_of_ne (ne_of_mem_erase hk)]

section Prob
variable [Fintype K] [Fintype D] [DecidableEq K] [DecidableEq D] [Fintype A] [MeasurableSpace A]
  [DiscreteMeasurableSpace A] (l : Load A K D)

/-- Common probability space: the fresh coordinate, the well-known coordinates, the noise. -/
noncomputable def common (A : Type*) [Fintype A] (v0 : K ⊕ D → ℝ≥0) (v1 : ℝ≥0) (H : ℕ) (σ : ℝ≥0) :
    Measure ((ℝ × (K ⊕ D → ℝ)) × (Fin H × A → ℝ)) :=
  ((gaussianReal 0 v1).prod (Measure.pi fun i => gaussianReal 0 (v0 i))).prod (noise A H σ)

instance (v0 : K ⊕ D → ℝ≥0) (v1 : ℝ≥0) (H : ℕ) (σ : ℝ≥0) : IsProbabilityMeasure (common A v0 v1 H σ) := by
  unfold common; infer_instance

omit [Fintype K] [Fintype D] [Fintype A] [MeasurableSpace A] [DiscreteMeasurableSpace A] [DecidableEq D] in
lemma val_update (w : K ⊕ D → ℝ) (x : ℝ) (j : K) [DecidableEq (K ⊕ D)] :
    l.val (Function.update w (Sum.inl j) x) = swap l.cls (l.val w) (fun a => l.m a + l.s a * x) j := by
  funext a
  unfold swap
  by_cases h : l.c a = Sum.inl j
  · rw [ite_eq_left (l.cls_eq.2 h)]; simp [Load.val, h]
  · rw [ite_eq_right (fun e => h (l.cls_eq.1 e))]; simp [Load.val, Function.update_of_ne h]

lemma coords_mp (v0 : K ⊕ D → ℝ≥0) (v1 : ℝ≥0) (j : K) :
    MeasurePreserving (fun p : ℝ × (K ⊕ D → ℝ) => Function.update p.2 (Sum.inl j) p.1)
      ((gaussianReal 0 v1).prod (Measure.pi fun i => gaussianReal 0 (v0 i))) (Load.coords v0 v1 j) := by
  have h := measurePreserving_update (fun i => gaussianReal 0 (v0 i)) (gaussianReal 0 v1) (Sum.inl j : K ⊕ D)
  have e : Load.coords v0 v1 j =
      Measure.pi (Function.update (fun i => gaussianReal 0 (v0 i)) (Sum.inl j) (gaussianReal 0 v1)) := by
    unfold Load.coords
    congr 1; funext i
    by_cases hi : i = Sum.inl j
    · subst hi; simp
    · simp [Function.update_of_ne hi]
  rw [e]; exact h

/-- Value under a belief given by coordinates. -/
lemma value_coords (v0 : K ⊕ D → ℝ≥0) (v1 : ℝ≥0) (j : K) (σ : ℝ≥0) (H : ℕ) {π : Policy A} (hπ : Meas π) :
    value (l.belief v0 v1 j) σ H π =
      ∫ p, earned π (l.val p.1) (table (l.val p.1) H p.2) H ∂((Load.coords v0 v1 j).prod (noise A H σ)) := by
  have mp : MeasurePreserving (Prod.map l.val id) ((Load.coords v0 v1 j).prod (noise A H σ))
      ((l.belief v0 v1 j).prod (noise A H σ)) := by
    have : IsProbabilityMeasure (l.belief v0 v1 j) := (Measure.isProbabilityMeasure_map_iff l.measurable_val.aemeasurable).2 inferInstance
    exact MeasurePreserving.prod ⟨l.measurable_val, rfl⟩ (MeasurePreserving.id _)
  unfold value
  rw [← mp.map_eq, integral_map mp.measurable.aemeasurable]
  · rfl
  · exact (measurable_earned hπ measurable_fst (measurable_table H) H).aestronglyMeasurable

lemma value_common (v0 : K ⊕ D → ℝ≥0) (v1 : ℝ≥0) (j : K) (σ : ℝ≥0) (H : ℕ) {π : Policy A} (hπ : Meas π) :
    value (l.belief v0 v1 j) σ H π = ∫ p, earned π (swap l.cls (l.val p.1.2) (fun a => l.m a + l.s a * p.1.1) j)
        (swapT l.cls (table (l.val p.1.2) H p.2) (table (fun a => l.m a + l.s a * p.1.1) H p.2) j) H
          ∂(common A v0 v1 H σ) := by
  have mp := (coords_mp v0 v1 j).prod (MeasurePreserving.id (noise A H σ))
  rw [value_coords l v0 v1 j σ H hπ, ← mp.map_eq, integral_map mp.measurable.aemeasurable]
  · unfold common
    refine integral_congr_ae (.of_forall fun p => ?_)
    simp only [Prod.map, id, val_update]
    congr 1
    funext t a
    simp only [table, swapT, swap]
    split_ifs <;> rfl
  · exact (measurable_earned hπ (l.measurable_val.comp measurable_fst)
      ((measurable_table H).comp ((l.measurable_val.comp measurable_fst).prodMk measurable_snd)) H).aestronglyMeasurable

/-- Total positive part of the well-known behaviours: what they could still hide. -/
noncomputable def leak (v0 : K ⊕ D → ℝ≥0) : ℝ := ∑ a, ∫ x, max (l.m a + l.s a * x) 0 ∂gaussianReal 0 (v0 (l.c a))

lemma integral_abs_gauss (v : ℝ≥0) : ∫ x, |x| ∂gaussianReal 0 v = 2 * √(v / (2 * Real.pi)) := by
  have e : ∀ x : ℝ, |x| = max x 0 + max (-x) 0 := fun x => by
    rcases le_total 0 x with h | h
    · simp [abs_of_nonneg h, h]
    · simp [abs_of_nonpos h, h]
  have i := (integrable_id_gauss 0 v)
  simp_rw [e]
  have i' : Integrable (fun x : ℝ => max (-x) 0) (gaussianReal 0 v) := i.neg.pos_part
  rw [integral_add i.pos_part i']
  have : ∫ x, max (-x) 0 ∂gaussianReal 0 v = ∫ x, max x 0 ∂gaussianReal 0 v := by
    have h := gaussianReal_map_neg (μ := 0) (v := v)
    rw [neg_zero] at h
    conv_rhs => rw [← h]
    rw [integral_map (by fun_prop) (by fun_prop)]
  rw [this, integral_pos_gauss]; ring

/-- **Ceiling without coverage.** Summed over the candidate histories, whatever the policy and however well it remembers
everything after the merge. -/
theorem value_sum_le [Fintype M] (mem : K → M) (π : M → Policy A) (hπ : ∀ k, Meas (π k)) (v0 : K ⊕ D → ℝ≥0) (v1 σ : ℝ≥0)
    (H : ℕ) : ∑ j, value (l.belief v0 v1 j) σ H (π (mem j)) ≤
      2 * √(v1 / (2 * Real.pi)) * reach M K H + Fintype.card K * (H * leak l v0) := by
  set P := common A v0 v1 H σ with hP
  let θ0 : (ℝ × (K ⊕ D → ℝ)) × (Fin H × A → ℝ) → A → ℝ := fun p => l.val p.1.2
  let θ1 : (ℝ × (K ⊕ D → ℝ)) × (Fin H × A → ℝ) → A → ℝ := fun p a => l.m a + l.s a * p.1.1
  have mp1 : MeasurePreserving (fun p : (ℝ × (K ⊕ D → ℝ)) × (Fin H × A → ℝ) => p.1.1) P (gaussianReal 0 v1) :=
    measurePreserving_fst.comp measurePreserving_fst
  have mp2 : ∀ i, MeasurePreserving (fun p : (ℝ × (K ⊕ D → ℝ)) × (Fin H × A → ℝ) => p.1.2 i) P (gaussianReal 0 (v0 i)) :=
    fun i => (measurePreserving_eval (fun i => gaussianReal 0 (v0 i)) i).comp
      (measurePreserving_snd.comp measurePreserving_fst)
  have i1 : Integrable (fun p : (ℝ × (K ⊕ D → ℝ)) × (Fin H × A → ℝ) => p.1.1) P :=
    mp1.integrable_comp_of_integrable (integrable_id_gauss 0 v1)
  have i2 : ∀ i, Integrable (fun p : (ℝ × (K ⊕ D → ℝ)) × (Fin H × A → ℝ) => p.1.2 i) P :=
    fun i => (mp2 i).integrable_comp_of_integrable (integrable_id_gauss 0 (v0 i))
  have iθ0 : ∀ a, Integrable (fun p => θ0 p a) P := fun a =>
    (integrable_const _).add ((i2 (l.c a)).const_mul _)
  have iθ1 : ∀ a, Integrable (fun p => θ1 p a) P := fun a => (integrable_const _).add (i1.const_mul _)
  have mθ0 : Measurable θ0 := l.measurable_val.comp (measurable_snd.comp measurable_fst)
  have mθ1 : Measurable θ1 := Measurable.of_eval fun a => by simp only [θ1]; fun_prop
  have msw : ∀ j, Measurable fun p => swap l.cls (θ0 p) (θ1 p) j := fun j => Measurable.of_eval fun a => by
    simp only [swap]; split_ifs
    · exact (measurable_pi_apply a).comp mθ1
    · exact (measurable_pi_apply a).comp mθ0
  have msT : ∀ j, Measurable fun p => swapT l.cls (table (θ0 p) H p.2) (table (θ1 p) H p.2) j := fun j =>
    Measurable.of_eval fun t => Measurable.of_eval fun a => by
      simp only [swapT, swap]; split_ifs
      · exact (measurable_pi_apply a).comp ((measurable_pi_apply t).comp
          ((measurable_table H).comp (mθ1.prodMk measurable_snd)))
      · exact (measurable_pi_apply a).comp ((measurable_pi_apply t).comp
          ((measurable_table H).comp (mθ0.prodMk measurable_snd)))
  simp_rw [value_common l v0 v1 _ σ H (hπ _), ← hP]
  rw [← integral_finsetSum]
  swap
  · intro j _
    refine integrable_earned (hπ _) (msw j) (msT j) H fun a => ?_
    simp only [swap]; split_ifs
    · exact iθ1 a
    · exact iθ0 a
  have iL : Integrable (fun p => ∑ a, max (θ0 p a) 0) P := integrable_finsetSum _ fun a _ => (iθ0 a).pos_part
  calc _ ≤ ∫ p, (|p.1.1| * reach M K H + Fintype.card K * (H * ∑ a, max (θ0 p a) 0)) ∂P := by
        refine integral_mono (integrable_finsetSum _ fun j _ => ?_)
          ((i1.abs.mul_const _).add ((iL.const_mul _).const_mul _)) fun p => ?_
        · refine integrable_earned (hπ _) (msw j) (msT j) H fun a => ?_
          simp only [swap]; split_ifs
          · exact iθ1 a
          · exact iθ0 a
        · refine sum_earned_le mem π l.cls (θ0 p) (θ1 p) _ _ H (abs_nonneg _)
            (sum_nonneg fun a _ => le_max_right _ _) (fun a ha => ?_) fun a => ?_
          · obtain ⟨j, hj⟩ := Option.ne_none_iff_exists'.1 ha
            simp only [θ1, l.hm a j (l.cls_eq.1 hj), zero_add]
            calc l.s a * p.1.1 ≤ |l.s a * p.1.1| := le_abs_self _
              _ = |l.s a| * |p.1.1| := abs_mul _ _
              _ ≤ 1 * |p.1.1| := by gcongr; exact l.hs a
              _ = _ := one_mul _
          · exact (le_max_left _ _).trans
              (single_le_sum (f := fun a => max (θ0 p a) 0) (fun a _ => le_max_right _ _) (mem_univ a))
    _ = _ := by
        rw [integral_add (i1.abs.mul_const _) ((iL.const_mul _).const_mul _), integral_mul_const, integral_const_mul,
          integral_const_mul, integral_finsetSum _ fun a _ => (iθ0 a).pos_part]
        have e1 : ∫ p, |p.1.1| ∂P = 2 * √(v1 / (2 * Real.pi)) := by
          rw [← integral_abs_gauss, ← mp1.map_eq, integral_map mp1.measurable.aemeasurable (by fun_prop)]
        have e2 : ∀ a, ∫ p, max (θ0 p a) 0 ∂P = ∫ x, max (l.m a + l.s a * x) 0 ∂gaussianReal 0 (v0 (l.c a)) := by
          intro a
          rw [← (mp2 (l.c a)).map_eq, integral_map (mp2 (l.c a)).measurable.aemeasurable (by fun_prop)]
          rfl
        rw [e1]; simp_rw [e2]; rfl

/-! ### With coverage: go to the untried behaviour, then commit -/

open Classical in
/-- Practise `J` for `m` steps, keep it if it paid on average, else go back to `b`. -/
noncomputable def probe (J b : A) (m : ℕ) : Policy A :=
  fun t h => if t < m then J else if 0 < ∑ s ∈ range m, h s then J else b

omit [Fintype A] [DiscreteMeasurableSpace A] in
lemma meas_probe (J b : A) (m : ℕ) : Meas (probe J b m) := by
  intro t
  unfold probe
  by_cases h : t < m
  · simp [h]
  · simp only [h, ite_false]
    exact Measurable.ite (measurableSet_lt measurable_const (by fun_prop)) measurable_const measurable_const

omit [Fintype A] [MeasurableSpace A] [DiscreteMeasurableSpace A] in
lemma hist_apply (π : Policy A) (Y : ℕ → A → ℝ) (t s : ℕ) (h : s < t) : hist π Y t s = Y s (act π Y s) := by
  induction t with
  | zero => omega
  | succ t ih =>
    rcases Nat.lt_succ_iff_lt_or_eq.1 h with h' | rfl
    · simp [hist, Function.update_of_ne h'.ne, ih h']
    · simp [hist, act]

omit [Fintype A] [MeasurableSpace A] [DiscreteMeasurableSpace A] in
open Classical in
lemma act_probe (J b : A) (m : ℕ) (Y : ℕ → A → ℝ) (t : ℕ) :
    act (probe J b m) Y t = if t < m then J else if 0 < ∑ s ∈ range m, Y s J then J else b := by
  by_cases h : t < m
  · simp [act, probe, h]
  · have e : ∑ s ∈ range m, hist (probe J b m) Y t s = ∑ s ∈ range m, Y s J := by
      refine sum_congr rfl fun s hs => ?_
      have hs' := mem_range.1 hs
      rw [hist_apply _ _ _ _ (by omega)]
      simp [act, probe, hs']
    simp only [act, probe, h, ite_false, e]

omit [Fintype A] [MeasurableSpace A] [DiscreteMeasurableSpace A] in
lemma earned_probe_ge (J b : A) {m H : ℕ} (hm : m ≤ H) (θ : A → ℝ) (Y : ℕ → A → ℝ) :
    m * θ J + (H - m : ℕ) * ((if 0 < ∑ s ∈ range m, Y s J then θ J else 0) - |θ b|) ≤
      earned (probe J b m) θ Y H := by
  classical
  unfold earned
  rw [← sum_range_add_sum_Ico _ hm]
  have e1 : ∑ t ∈ range m, θ (act (probe J b m) Y t) = m * θ J := by
    rw [sum_congr rfl fun t ht => by rw [act_probe, ite_eq_left (mem_range.1 ht)]]; simp
  have e2 : (H - m : ℕ) * ((if 0 < ∑ s ∈ range m, Y s J then θ J else 0) - |θ b|) ≤
      ∑ t ∈ Ico m H, θ (act (probe J b m) Y t) := by
    rw [← nsmul_eq_mul, ← Nat.card_Ico]
    refine card_nsmul_le_sum _ _ _ fun t ht => ?_
    rw [act_probe, ite_eq_right (not_lt.2 (mem_Ico.1 ht).1)]
    split_ifs
    · linarith [abs_nonneg (θ b)]
    · linarith [neg_abs_le (θ b)]
  rw [e1]; gcongr

/-- **What coverage buys.** -/
theorem value_probe_ge (v0 : K ⊕ D → ℝ≥0) (v1 σ : ℝ≥0) (hσ : 0 < σ) (j j' : K) (hj : j' ≠ j) (J b : A)
    (hJ : l.c J = Sum.inl j) (hJs : l.s J = 1) (hb : l.c b = Sum.inl j') {m H : ℕ} (hm0 : 0 < m) (hm : m ≤ H) :
    (H - m : ℕ) * (√(v1 / (2 * Real.pi)) * √(m * v1 / (m * v1 + σ)) - √(v0 (Sum.inl j'))) ≤
      value (l.belief v0 v1 j) σ H (probe J b m) := by
  rw [value_coords l v0 v1 j σ H (meas_probe J b m)]
  set P := (Load.coords v0 v1 j).prod (noise A H σ) with hP
  let X : (K ⊕ D → ℝ) × (Fin H × A → ℝ) → ℝ := fun p => p.1 (Sum.inl j)
  let E : (K ⊕ D → ℝ) × (Fin H × A → ℝ) → ℝ := fun p => ∑ s : Fin m, p.2 (Fin.castLE hm s, J)
  let S : (K ⊕ D → ℝ) × (Fin H × A → ℝ) → ℝ := fun p => m * X p + E p
  have mpc : ∀ i, MeasurePreserving (fun p : (K ⊕ D → ℝ) × (Fin H × A → ℝ) => p.1 i) P
      (gaussianReal 0 (Function.update v0 (Sum.inl j) v1 i)) := fun i =>
    (measurePreserving_eval (fun i => gaussianReal 0 (Function.update v0 (Sum.inl j) v1 i)) i).comp measurePreserving_fst
  have mpn : ∀ i, MeasurePreserving (fun p : (K ⊕ D → ℝ) × (Fin H × A → ℝ) => p.2 i) P (gaussianReal 0 σ) := fun i =>
    (measurePreserving_eval (fun _ : Fin H × A => gaussianReal 0 σ) i).comp measurePreserving_snd
  have hgauss : HasGaussianLaw (id : (K ⊕ D → ℝ) × (Fin H × A → ℝ) → _) P := by
    have h1 : HasGaussianLaw (id : (K ⊕ D → ℝ) → _) (Load.coords v0 v1 j) := by
      have := (iIndepFun_pi (μ := fun i => gaussianReal 0 (Function.update v0 (Sum.inl j : K ⊕ D) v1 i))
        (X := fun _ x => x) fun i => aemeasurable_id).hasGaussianLaw fun i => ?_
      · exact this
      · exact HasLaw.hasGaussianLaw (μ := gaussianReal 0 _) ⟨(measurable_pi_apply i).aemeasurable, (measurePreserving_eval _ i).map_eq⟩
    have h2 : HasGaussianLaw (id : (Fin H × A → ℝ) → _) (noise A H σ) := by
      have := (iIndepFun_pi (μ := fun _ : Fin H × A => gaussianReal 0 σ)
        (X := fun _ x => x) fun i => aemeasurable_id).hasGaussianLaw fun i => ?_
      · exact this
      · exact HasLaw.hasGaussianLaw (μ := gaussianReal 0 σ) ⟨(measurable_pi_apply i).aemeasurable, (measurePreserving_eval _ i).map_eq⟩
    have := h1.isGaussian_map
    have := h2.isGaussian_map
    rw [Measure.map_id] at *
    exact IsGaussian.hasGaussianLaw_id
  have gXS : HasGaussianLaw (fun p => (X p, S p)) P := by
    let LX : (K ⊕ D → ℝ) × (Fin H × A → ℝ) →L[ℝ] ℝ :=
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : K ⊕ D => ℝ) (Sum.inl j)).comp (ContinuousLinearMap.fst ℝ _ _)
    let LE : (K ⊕ D → ℝ) × (Fin H × A → ℝ) →L[ℝ] ℝ :=
      (∑ s : Fin m, ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin H × A => ℝ) (Fin.castLE hm s, J)).comp
        (ContinuousLinearMap.snd ℝ _ _)
    have := hgauss.map_fun (LX.prod ((m : ℝ) • LX + LE))
    convert this using 2 with p
    simp [LX, LE, X, S, E, _root_.sum_apply]
  have mX : Measurable X := by fun_prop
  have mE : Measurable E := by fun_prop
  have mS : Measurable S := by fun_prop
  have hX0 : ∫ p, X p ∂P = 0 := by
    have := (mpc (Sum.inl j)).map_eq
    calc ∫ p, X p ∂P = ∫ x, x ∂(P.map X) := (integral_map mX.aemeasurable (f := fun x : ℝ => x) (by fun_prop)).symm
      _ = 0 := by rw [this]; simp
  have iN : ∀ i, Integrable (fun p : (K ⊕ D → ℝ) × (Fin H × A → ℝ) => p.2 i) P := fun i =>
    (mpn i).integrable_comp_of_integrable (integrable_id_gauss 0 σ)
  have hN0 : ∀ i, ∫ p, p.2 i ∂P = 0 := fun i => by
    calc ∫ p, p.2 i ∂P = ∫ x, x ∂(P.map fun p => p.2 i) :=
          (integral_map (mpn i).measurable.aemeasurable (f := fun x : ℝ => x) (by fun_prop)).symm
      _ = 0 := by rw [(mpn i).map_eq]; simp
  have iC : ∀ i, Integrable (fun p : (K ⊕ D → ℝ) × (Fin H × A → ℝ) => p.1 i) P := fun i =>
    (mpc i).integrable_comp_of_integrable (integrable_id_gauss 0 _)
  have hE0 : ∫ p, E p ∂P = 0 := by
    simp only [E]; rw [integral_finsetSum _ fun s _ => iN _]; simp [hN0]
  have iE : Integrable E P := integrable_finsetSum _ fun s _ => iN _
  have hS0 : ∫ p, S p ∂P = 0 := by
    simp only [S]; rw [integral_add ((iC _).const_mul _) iE, integral_const_mul, hX0, hE0]; simp
  have lX : MemLp X 2 P := gXS.fst.memLp_two
  have lN : ∀ i, MemLp (fun p : (K ⊕ D → ℝ) × (Fin H × A → ℝ) => p.2 i) 2 P := fun i =>
    (memLp_id_gaussianReal (μ := 0) (v := σ) 2).comp_measurePreserving (mpn i)
  have lE : MemLp E 2 P := memLp_finsetSum _ fun s _ => lN _
  have hXE : IndepFun X E P :=
    indepFun_prod (μ := Load.coords v0 v1 j) (ν := noise A H σ) (X := fun w => w (Sum.inl j))
      (Y := fun ε : Fin H × A → ℝ => ∑ s : Fin m, ε (Fin.castLE hm s, J)) (by fun_prop) (by fun_prop)
  have vX : Var[X; P] = v1 := by
    have h := (mpc (Sum.inl j)).variance_fun_comp (f := fun x : ℝ => x) (by fun_prop)
    simpa using h
  have vN : ∀ i, Var[fun p => p.2 i; P] = σ := fun i => by
    have h := (mpn i).variance_fun_comp (f := fun x : ℝ => x) (by fun_prop)
    simpa using h
  have vE : Var[E; P] = m * σ := by
    let E' : (Fin H × A → ℝ) → ℝ := fun ε => ∑ s : Fin m, ε (Fin.castLE hm s, J)
    have h0 := (measurePreserving_snd (μ := Load.coords v0 v1 j) (ν := noise A H σ)).variance_fun_comp
      (f := E') (by fun_prop)
    have hi : iIndepFun (fun (i : Fin H × A) (ε : Fin H × A → ℝ) => ε i) (noise A H σ) :=
      iIndepFun_pi (μ := fun _ : Fin H × A => gaussianReal 0 σ) (X := fun _ (x : ℝ) => x) fun i => aemeasurable_id
    have mp : ∀ i, MeasurePreserving (fun ε : Fin H × A → ℝ => ε i) (noise A H σ) (gaussianReal 0 σ) :=
      fun i => measurePreserving_eval (fun _ : Fin H × A => gaussianReal 0 σ) i
    have h := IndepFun.variance_sum (μ := noise A H σ) (s := (univ : Finset (Fin m)))
      (X := fun s ε => ε (Fin.castLE hm s, J))
      (fun s _ => (memLp_id_gaussianReal (μ := 0) (v := σ) 2).comp_measurePreserving (mp _))
      fun a _ b _ hab => hi.indepFun (by simpa using hab)
    have e : E' = ∑ s : Fin m, fun ε : Fin H × A → ℝ => ε (Fin.castLE hm s, J) := by
      funext p; simp [E']
    have vN' : ∀ i, Var[fun ε : Fin H × A → ℝ => ε i; noise A H σ] = σ := fun i => by
      have h := (mp i).variance_fun_comp (f := fun x : ℝ => x) (by fun_prop)
      simpa using h
    calc Var[E; P] = Var[E'; noise A H σ] := h0
      _ = _ := by rw [e, h]; simp [vN']
  have cXS : cov[X, S; P] = m * v1 := by
    have : S = fun p => m * X p + E p := rfl
    rw [this, show (fun p => m * X p + E p) = (fun p => m * X p) + E from rfl, covariance_add_right lX (lX.const_mul _) lE, covariance_const_mul_right, covariance_self mX.aemeasurable,
      vX, hXE.covariance_eq_zero lX lE, add_zero]
  have vS : Var[S; P] = m * (m * v1 + σ) := by
    have hi : IndepFun (fun p => m * X p) E P := hXE.comp (measurable_const_mul (m : ℝ)) measurable_id
    have : S = fun p => m * X p + E p := rfl
    rw [this, hi.variance_fun_add (lX.const_mul _) lE, variance_const_mul, vX, vE]; ring
  have hm0' : (0 : ℝ) < m := by exact_mod_cast hm0
  have hσ' : (0 : ℝ) < σ := by exact_mod_cast hσ
  have hv1 : (0 : ℝ) ≤ v1 := v1.2
  have gain := integral_mul_pos gXS mX mS hX0 hS0 (by rw [vS]; positivity)
  have gain' : ∫ p, (if 0 < S p then X p else 0) ∂P = √(v1 / (2 * Real.pi)) * √(m * v1 / (m * v1 + σ)) := by
    rw [gain, cXS, vS, ← Real.sqrt_mul (by positivity)]
    symm
    rw [eq_div_iff (by positivity), ← Real.sqrt_mul (by positivity)]
    rw [show v1 / (2 * Real.pi) * (m * v1 / (m * v1 + σ)) * (2 * Real.pi * (m * (m * v1 + σ))) = ((m * v1 : ℝ)) ^ 2 by
      field_simp]
    exact Real.sqrt_sq (by positivity)
  have hbs : ∫ p, |l.val p.1 b| ∂P ≤ √(v0 (Sum.inl j')) := by
    calc ∫ p, |l.val p.1 b| ∂P ≤ ∫ p, |p.1 (Sum.inl j')| ∂P := by
          refine integral_mono ?_ (iC _).abs fun p => ?_
          · exact ((integrable_const _).add ((iC (l.c b)).const_mul _)).abs
          · simp only [Load.val, hb, l.hm b j' hb, zero_add, abs_mul]
            calc _ ≤ 1 * |p.1 (Sum.inl j')| := by gcongr; exact l.hs b
              _ = _ := one_mul _
      _ = ∫ x, |x| ∂gaussianReal 0 (v0 (Sum.inl j')) := by
          have h := (mpc (Sum.inl j')).map_eq
          rw [Function.update_of_ne (by simpa using hj)] at h
          rw [← h, integral_map (mpc _).measurable.aemeasurable (by fun_prop)]
      _ ≤ _ := integral_abs_gauss_le _
  have iθ : ∀ a, Integrable (fun p : (K ⊕ D → ℝ) × (Fin H × A → ℝ) => l.val p.1 a) P := fun a =>
    (integrable_const _).add ((iC (l.c a)).const_mul _)
  have iG : Integrable (fun p => if 0 < S p then X p else 0) P :=
    Integrable.mono' (iC (Sum.inl j)).abs (Measurable.ite (measurableSet_lt measurable_const mS) mX
      measurable_const).aestronglyMeasurable (.of_forall fun p => by
        show ‖if 0 < S p then X p else 0‖ ≤ |X p|
        split_ifs <;> simp)
  calc _ ≤ ∫ p, (m * X p + (H - m : ℕ) * ((if 0 < S p then X p else 0) - |l.val p.1 b|)) ∂P := by
        have iB : Integrable (fun p => (H - m : ℕ) * ((if 0 < S p then X p else 0) - |l.val p.1 b|)) P :=
          (iG.sub (iθ b).abs).const_mul _
        rw [integral_add ((iC _).const_mul _) iB, integral_const_mul, hX0,
          integral_const_mul, integral_sub iG (iθ b).abs, gain', mul_zero, zero_add]
        gcongr
    _ ≤ _ := by
        refine integral_mono (((iC _).const_mul _).add ((iG.sub (iθ b).abs).const_mul _)) ?_ fun p => ?_
        · exact integrable_earned (meas_probe J b m) (l.measurable_val.comp measurable_fst)
            ((measurable_table H).comp ((l.measurable_val.comp measurable_fst).prodMk measurable_snd)) H iθ
        · have h := earned_probe_ge J b hm (l.val p.1) (table (l.val p.1) H p.2)
          have eX : l.val p.1 J = X p := by simp [Load.val, hJ, hJs, l.hm J j hJ, X]
          have eS : ∑ s ∈ range m, table (l.val p.1) H p.2 s J = S p := by
            rw [← Fin.sum_univ_eq_sum_range (fun s => table (l.val p.1) H p.2 s J) m]
            simp only [table, eX, S, E, sum_add_distrib]
            congr 1
            · simp
            · refine sum_congr rfl fun s _ => ?_
              rw [dite_eq_left (lt_of_lt_of_le s.2 hm)]; rfl
          rw [eS, eX] at h
          exact h

/-- **Loss of a memory that cannot tell the candidate histories apart**, summed over them, in full generality.
`probe` knows which behaviour is untried and nothing else, so it is a lower bound on the Bayes-optimal value. -/
theorem coverage_loss [Fintype M] (mem : K → M) (π : M → Policy A) (hπ : ∀ k, Meas (π k)) (v0 : K ⊕ D → ℝ≥0)
    (u v1 σ : ℝ≥0) (hσ : 0 < σ) (hu : ∀ k, v0 (Sum.inl k) = u) (arm : K → A) (harm : ∀ j, l.c (arm j) = Sum.inl j)
    (hs : ∀ j, l.s (arm j) = 1) (other : K → K) (hother : ∀ j, other j ≠ j) {m H : ℕ} (hm0 : 0 < m) (hm : m ≤ H) :
    Fintype.card K * ((H - m : ℕ) * (√(v1 / (2 * Real.pi)) * √(m * v1 / (m * v1 + σ)) - √u) - H * leak l v0)
        - 2 * √(v1 / (2 * Real.pi)) * reach M K H ≤
      ∑ j, (value (l.belief v0 v1 j) σ H (probe (arm j) (arm (other j)) m)
        - value (l.belief v0 v1 j) σ H (π (mem j))) := by
  have h1 := value_sum_le l mem π hπ v0 v1 σ H
  have h2 : ∑ _j : K, ((H - m : ℕ) * (√(v1 / (2 * Real.pi)) * √(m * v1 / (m * v1 + σ)) - √u)) ≤
      ∑ j, value (l.belief v0 v1 j) σ H (probe (arm j) (arm (other j)) m) := by
    refine sum_le_sum fun j _ => ?_
    have := value_probe_ge l v0 v1 σ hσ j (other j) (hother j) (arm j) (arm (other j)) (harm j) (hs j) (harm _) hm0 hm
    rwa [hu] at this
  rw [sum_const, card_univ, nsmul_eq_mul] at h2
  rw [sum_sub_distrib]
  linarith

omit [DecidableEq K] in
lemma reach_le [Fintype M] (H : ℕ) : (reach M K H : ℝ) ≤ Fintype.card M * (H * (H + 1) / 2) := by
  have h : (reach M K H : ℝ) ≤ ∑ t ∈ range H, (Fintype.card M : ℝ) * (t + 1) := by
    unfold reach; push_cast
    exact sum_le_sum fun t _ => min_le_left _ _
  have e : ∀ n : ℕ, ∑ t ∈ range n, ((t : ℝ) + 1) = n * (n + 1) / 2 := by
    intro n; induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, ih]; push_cast; ring
  rwa [← mul_sum, e] at h

/-- Readable form. Remaining life `H = 4m`; one candidate's variance satisfies `m v1 ≥ σ`; at least `8 H |M|`
candidates, `|M|` the number of values the extra memory can take. Average loss at least `H sqrt(v1) / 10`. -/
theorem coverage_loss_linear [Fintype M] (mem : K → M) (π : M → Policy A) (hπ : ∀ k, Meas (π k)) (v0 : K ⊕ D → ℝ≥0)
    (u v1 σ : ℝ≥0) (hσ : 0 < σ) (hu : ∀ k, v0 (Sum.inl k) = u) (arm : K → A) (harm : ∀ j, l.c (arm j) = Sum.inl j)
    (hs : ∀ j, l.s (arm j) = 1) (other : K → K) (hother : ∀ j, other j ≠ j) {m : ℕ} (hm0 : 0 < m)
    (hv : (σ : ℝ) ≤ m * v1) (hK : 8 * (4 * m) * Fintype.card M ≤ Fintype.card K) (hleak : √u + leak l v0 ≤ √v1 / 25) :
    Fintype.card K * ((4 * m : ℕ) * √v1 / 10) ≤
      ∑ j, (value (l.belief v0 v1 j) σ (4 * m) (probe (arm j) (arm (other j)) m)
        - value (l.belief v0 v1 j) σ (4 * m) (π (mem j))) := by
  refine le_trans ?_ (coverage_loss l mem π hπ v0 u v1 σ hσ hu arm harm hs other hother hm0 (by omega))
  have hσ' : (0 : ℝ) < σ := by exact_mod_cast hσ
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm0
  have hv1 : (0 : ℝ) < v1 := by
    by_contra h
    have : (v1 : ℝ) = 0 := le_antisymm (not_lt.1 h) v1.2
    rw [this] at hv; linarith
  set r := √(v1 : ℝ) with hr
  have hr0 : 0 < r := Real.sqrt_pos.2 hv1
  set g := √(v1 / (2 * Real.pi)) with hg
  -- 0.398 r ≤ g ≤ 0.4 r
  have hg2 : g ^ 2 = v1 / (2 * Real.pi) := Real.sq_sqrt (by positivity)
  have hr2 : r ^ 2 = v1 := Real.sq_sqrt hv1.le
  have hg0 : 0 ≤ g := Real.sqrt_nonneg _
  have glo : 398 / 1000 * r ≤ g := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [mul_pow, hr2, le_div_iff₀ (by positivity)]
    have := Real.pi_lt_d2
    nlinarith
  have hρ : 7 / 10 ≤ √(m * v1 / (m * v1 + σ)) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [le_div_iff₀ (by positivity)]; nlinarith
  have hR := reach_le (K := K) (M := M) (4 * m)
  have hK' : (8 * (4 * m) * Fintype.card M : ℝ) ≤ Fintype.card K := by exact_mod_cast hK
  have hR' : (reach M K (4 * m) : ℝ) ≤ Fintype.card K * (5 * m / 16) := by
    push_cast at hR
    have : (Fintype.card M : ℝ) * (4 * m * (4 * m + 1) / 2) ≤ (8 * (4 * m) * Fintype.card M) * (5 * m / 16) := by
      have : (0 : ℝ) ≤ Fintype.card M * m * (m - 1) := by
        have : (0 : ℝ) ≤ (m : ℝ) - 1 := by linarith
        positivity
      nlinarith
    exact hR.trans (this.trans (by gcongr))
  have hKn : (0 : ℝ) ≤ Fintype.card K := by positivity
  have e : ((4 * m - m : ℕ) : ℝ) = 3 * m := by rw [show 4 * m - m = 3 * m by omega]; push_cast; ring
  rw [e]
  have hlk : 0 ≤ leak l v0 := sum_nonneg fun a _ => integral_nonneg fun x => le_max_right _ _
  have hu0 : 0 ≤ √(u : ℝ) := Real.sqrt_nonneg _
  have key : (4 * m : ℕ) * r / 10 ≤ 3 * m * (g * √(m * v1 / (m * v1 + σ)) - √u) - (4 * m : ℕ) * leak l v0
      - 2 * g * (5 * m / 16) := by
    push_cast
    have a1 : g * (7 / 10) ≤ g * √(m * v1 / (m * v1 + σ)) := by gcongr
    have : 4 * r / 10 ≤ 3 * (g * (7 / 10) - √u) - 4 * leak l v0 - 2 * g * (5 / 16) := by nlinarith
    calc _ = m * (4 * r / 10) := by ring
      _ ≤ m * (3 * (g * √(m * v1 / (m * v1 + σ)) - √u) - 4 * leak l v0 - 2 * g * (5 / 16)) := by
          gcongr; linarith
      _ = _ := by ring
  have h3 : 2 * g * reach M K (4 * m) ≤ 2 * g * (Fintype.card K * (5 * m / 16)) := by gcongr
  nlinarith [mul_le_mul_of_nonneg_left key hKn]

end Prob
end Necessity
