import BamdpProbe

/-!
# Balancing expected losses is within `|A| (1 + log N)` of every other way of trying, whatever the prior

Behaviour `a` loses `Δ a` per try against the best behaviour, and `Δ` is unknown. The rule tries a behaviour with the least
`(count + 1) * E[Δ | outcomes so far]`. `balanced_le`: its expected loss over `N` tries is at most `|A| (1 + log N)` times that of any other
adaptive way of trying that draws no lots of its own, so also of the Bayes optimum. The prior, the noise and the dependence between behaviours are arbitrary. In particular a
behaviour may only reveal which other behaviour is worth trying.

Proof. Give every behaviour its own list of outcomes, the same for both agents. After counts `c` that add up to less than `N`, the other agent
`O` must at some point try some `b` more than `c b` times, and until then it has seen only outcomes within `c`. So the rule could tell which `b`, and
`(c b + 1) Δ b` is at most what `O` loses in total. The rule's own choice loses at most that divided by its count plus one, and those sum to
a logarithm per behaviour.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp

section Streams
variable {Ω A : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [Fintype A] [DecidableEq A] {𝒢 : (A → ℕ) → MeasurableSpace Ω} {N : ℕ}

/-- A way of trying behaviours for `N` steps. `cnt t` counts the tries before step `t`, and what is done after the counts `c` may depend only
on `𝒢 c`: the first `c a` outcomes of each behaviour `a`. -/
structure Run (𝒢 : (A → ℕ) → MeasurableSpace Ω) (N : ℕ) where
  cnt : ℕ → Ω → A → ℕ
  act : ℕ → Ω → A
  start : ∀ ω, cnt 0 ω = 0
  step : ∀ t ω, cnt (t + 1) ω = cnt t ω + Pi.single (act t ω) 1
  adapted : ∀ t < N, ∀ c a, MeasurableSet[𝒢 c] {ω | cnt t ω = c ∧ act t ω = a}

namespace Run
variable (R : Run 𝒢 N)

lemma sum_cnt (t : ℕ) (ω : Ω) : ∑ a, R.cnt t ω a = t := by
  induction t with
  | zero => simp [R.start]
  | succ t ih => simp [R.step, Finset.sum_add_distrib, ih]

lemma cnt_mono (ω : Ω) (b : A) : Monotone fun t => R.cnt t ω b :=
  monotone_nat_of_le_succ fun t => by simp [R.step]

/-- What a run loses when a try of `a` costs `Δ a`. -/
noncomputable def cost (Δ : A → Ω → ℝ≥0∞) (n : ℕ) (ω : Ω) : ℝ≥0∞ := ∑ t ∈ Finset.range n, Δ (R.act t ω) ω

lemma cnt_mul_le (Δ : A → Ω → ℝ≥0∞) (n : ℕ) (ω : Ω) (b : A) : (R.cnt n ω b : ℝ≥0∞) * Δ b ω ≤ R.cost Δ n ω := by
  induction n with
  | zero => simp [R.start]
  | succ n ih =>
    rw [cost, Finset.sum_range_succ, R.step]
    by_cases h : b = R.act n ω
    · subst h; simp only [Pi.add_apply, Pi.single_eq_same, Nat.cast_add, Nat.cast_one, add_mul, one_mul]; exact add_le_add_left ih _
    · simp only [Pi.add_apply, Pi.single_eq_of_ne h, add_zero]; exact ih.trans le_self_add

/-- Any `N` tries exceed any counts that add up to less than `N`, and up to that moment only outcomes within the counts were used. -/
lemma exceeds {c : A → ℕ} (hc : ∑ a, c a < N) (ω : Ω) : ∃ b, ∃ j < N, R.cnt j ω ≤ c ∧ R.cnt j ω b = c b ∧ R.act j ω = b := by
  by_contra h
  push Not at h
  have key : ∀ j ≤ N, R.cnt j ω ≤ c := by
    intro j
    induction j with
    | zero => intro _; rw [R.start]; exact fun _ => Nat.zero_le _
    | succ j ih =>
      intro hj a
      have h1 := ih (Nat.le_of_succ_le hj)
      have h2 : R.act j ω = a → R.cnt j ω a ≠ c a := fun e1 e2 => h a j hj h1 e2 e1
      have h3 := h1 a
      rw [R.step, Pi.add_apply]
      by_cases e : a = R.act j ω
      · have h4 := h2 e.symm; subst e; rw [Pi.single_eq_same]; exact Nat.lt_of_le_of_ne h3 h4
      · rw [Pi.single_eq_of_ne e]; omega
  have := Finset.sum_le_sum fun a (_ : a ∈ Finset.univ) => key N le_rfl a
  rw [R.sum_cnt] at this
  omega

/-- The event that `b` is a behaviour the run tries beyond `c`, seen from outcomes within `c`. -/
def beyond (c : A → ℕ) (b : A) : Set Ω := {ω | ∃ j < N, R.cnt j ω ≤ c ∧ R.cnt j ω b = c b ∧ R.act j ω = b}

lemma beyond_meas (h𝒢 : Monotone 𝒢) (c : A → ℕ) (b : A) : MeasurableSet[𝒢 c] (R.beyond c b) := by
  have e : R.beyond c b = ⋃ j ∈ Finset.range N, ⋃ d ∈ {d : A → ℕ | d ≤ c ∧ d b = c b}, {ω | R.cnt j ω = d ∧ R.act j ω = b} := by
    ext ω; simp only [beyond, Set.mem_setOf_eq, Set.mem_iUnion, Finset.mem_range, exists_prop]
    constructor
    · rintro ⟨j, hj, h1, h2, h3⟩; exact ⟨j, hj, _, ⟨h1, h2⟩, rfl, h3⟩
    · rintro ⟨j, hj, d, ⟨h1, h2⟩, rfl, h3⟩; exact ⟨j, hj, h1, h2, h3⟩
  rw [e]
  refine @Finset.measurableSet_biUnion _ _ (𝒢 c) _ _ fun j hj => ?_
  refine @MeasurableSet.biUnion _ _ (𝒢 c) _ _ (Set.to_countable _) fun d hd => h𝒢 hd.1 _ (R.adapted j (Finset.mem_range.1 hj) d b)

lemma beyond_le (Δ : A → Ω → ℝ≥0∞) {c : A → ℕ} {b : A} {ω : Ω} (h : ω ∈ R.beyond c b) : ((c b : ℝ≥0∞) + 1) * Δ b ω ≤ R.cost Δ N ω := by
  obtain ⟨j, hj, -, h2, h3⟩ := h
  refine le_trans (mul_le_mul_left ?_ _) (R.cnt_mul_le Δ N ω b)
  have h4 := R.cnt_mono ω b (Nat.succ_le_of_lt hj)
  simp only [R.step, Pi.add_apply, h2, h3, Pi.single_eq_same, Nat.succ_eq_add_one] at h4
  exact_mod_cast h4

lemma recip_sum_le (n : ℕ) : ∑ i ∈ Finset.range n, ((i : ℝ) + 1)⁻¹ ≤ 1 + Real.log n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    · have hn' : (0 : ℝ) < n := by exact_mod_cast hn
      have h := Real.one_sub_inv_le_log_of_pos (x := ((n : ℝ) + 1) / n) (by positivity)
      rw [Real.log_div (by positivity) hn'.ne', inv_div] at h
      have e : 1 - (n : ℝ) / (n + 1) = ((n : ℝ) + 1)⁻¹ := by field_simp; ring
      rw [Finset.sum_range_succ]; push_cast; linarith

/-- Tries of one behaviour are discounted harmonically. -/
lemma harmonic_sum (n : ℕ) (ω : Ω) :
    ∑ t ∈ Finset.range n, ((R.cnt t ω (R.act t ω) : ℝ) + 1)⁻¹ = ∑ a, ∑ i ∈ Finset.range (R.cnt n ω a), ((i : ℝ) + 1)⁻¹ := by
  induction n with
  | zero => simp [R.start]
  | succ n ih =>
    have h : ∀ a, ∑ i ∈ Finset.range (R.cnt (n + 1) ω a), ((i : ℝ) + 1)⁻¹ =
        ∑ i ∈ Finset.range (R.cnt n ω a), ((i : ℝ) + 1)⁻¹ + if a = R.act n ω then ((R.cnt n ω (R.act n ω) : ℝ) + 1)⁻¹ else 0 := by
      intro a
      rw [R.step, Pi.add_apply]
      by_cases e : a = R.act n ω
      · subst e; rw [Pi.single_eq_same, Finset.sum_range_succ, if_pos rfl]
      · rw [Pi.single_eq_of_ne e, if_neg e, add_zero, add_zero]
    rw [Finset.sum_range_succ, ih, Finset.sum_congr rfl fun a _ => h a, Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ,
      if_pos (Finset.mem_univ _)]

lemma harmonic_sum_le (hN : 1 ≤ N) (ω : Ω) :
    ∑ t ∈ Finset.range N, ((R.cnt t ω (R.act t ω) : ℝ) + 1)⁻¹ ≤ Fintype.card A * (1 + Real.log N) := by
  rw [R.harmonic_sum]
  refine (Finset.sum_le_sum fun a _ => ?_).trans_eq (by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul])
  refine (recip_sum_le _).trans (add_le_add_right ?_ _)
  have h : R.cnt N ω a ≤ N := (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ a)).trans_eq (R.sum_cnt N ω)
  rcases Nat.eq_zero_or_pos (R.cnt N ω a) with e | e
  · rw [e]; simp only [Nat.cast_zero, Real.log_zero]; exact Real.log_nonneg (by exact_mod_cast hN)
  · exact Real.log_le_log (by exact_mod_cast e) (by exact_mod_cast h)

end Run

lemma lintegral_le_of_pieces {ι : Type*} [Countable ι] {S : ι → Set Ω} (hS : ∀ i, MeasurableSet (S i)) (hd : Pairwise (Function.onFun Disjoint S))
    (hc : ⋃ i, S i = Set.univ) {f g : Ω → ℝ≥0∞} (h : ∀ i, ∫⁻ ω in S i, f ω ∂μ ≤ ∫⁻ ω in S i, g ω ∂μ) : ∫⁻ ω, f ω ∂μ ≤ ∫⁻ ω, g ω ∂μ := by
  rw [← setLIntegral_univ f, ← setLIntegral_univ g, ← hc, lintegral_iUnion hS hd, lintegral_iUnion hS hd]
  exact ENNReal.tsum_le_tsum h

namespace Run
variable {Δ : A → Ω → ℝ≥0∞}

lemma pair_meas [MeasurableSpace A] [MeasurableSingletonClass A] (R : Run 𝒢 N) (hle : ∀ c, 𝒢 c ≤ mΩ) {t : ℕ} (ht : t < N) :
    Measurable fun ω => (R.cnt t ω, R.act t ω) := by
  refine measurable_to_countable' fun i => ?_
  have e : (fun ω => (R.cnt t ω, R.act t ω)) ⁻¹' {i} = {ω | R.cnt t ω = i.1 ∧ R.act t ω = i.2} := by ext ω; simp [Prod.ext_iff]
  rw [e]; exact hle _ _ (R.adapted t ht i.1 i.2)

lemma act_cost_meas (R : Run 𝒢 N) (hle : ∀ c, 𝒢 c ≤ mΩ) (hΔ : ∀ a, Measurable (Δ a)) {t : ℕ} (ht : t < N) :
    Measurable fun ω => Δ (R.act t ω) ω := by
  letI : MeasurableSpace A := ⊤
  exact (measurable_from_prod_countable_right (f := fun p : A × Ω => Δ p.1 p.2) hΔ).comp ((R.pair_meas hle ht).snd.prodMk measurable_id)

lemma cost_meas (R : Run 𝒢 N) (hle : ∀ c, 𝒢 c ≤ mΩ) (hΔ : ∀ a, Measurable (Δ a)) : Measurable (R.cost Δ N) :=
  Finset.measurable_sum _ fun _ ht => R.act_cost_meas hle hΔ (Finset.mem_range.1 ht)

/-- The weight `1 / (count + 1)` of the behaviour tried at step `t`. -/
noncomputable def wt (R : Run 𝒢 N) (t : ℕ) (ω : Ω) : ℝ≥0∞ := ((R.cnt t ω (R.act t ω) : ℝ≥0∞) + 1)⁻¹

lemma wt_meas (R : Run 𝒢 N) (hle : ∀ c, 𝒢 c ≤ mΩ) {t : ℕ} (ht : t < N) : Measurable (R.wt t) := by
  letI : MeasurableSpace A := ⊤
  have h : Measurable fun i : (A → ℕ) × A => ((i.1 i.2 : ℕ) : ℝ≥0∞) := measurable_of_countable _
  have h1 : Measurable fun ω => ((R.cnt t ω (R.act t ω) : ℕ) : ℝ≥0∞) := h.comp (R.pair_meas hle ht)
  exact (h1.add_const 1).inv

lemma sum_wt_le (R : Run 𝒢 N) (hN : 1 ≤ N) (ω : Ω) :
    ∑ t ∈ Finset.range N, R.wt t ω ≤ ENNReal.ofReal (Fintype.card A * (1 + Real.log N)) := by
  have h0 : ∀ t ∈ Finset.range N, (0 : ℝ) ≤ ((R.cnt t ω (R.act t ω) : ℝ) + 1)⁻¹ := fun t _ => by positivity
  refine le_trans ?_ ((ENNReal.ofReal_sum_of_nonneg h0).symm.trans_le (ENNReal.ofReal_le_ofReal (R.harmonic_sum_le hN ω)))
  refine Finset.sum_le_sum fun t _ => le_of_eq ?_
  rw [wt, ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_add (by positivity) one_pos.le, ENNReal.ofReal_natCast, ENNReal.ofReal_one]

/-- `R` always tries a behaviour whose expected loss, times one more than its count, is at most `κ` times that of every other, given the
outcomes so far. The condition is stated as an integral over every event those outcomes decide. -/
def Balanced (R : Run 𝒢 N) (μ : Measure Ω) (Δ : A → Ω → ℝ≥0∞) (κ : ℝ≥0∞) : Prop :=
  ∀ t < N, ∀ c a b, ∀ D, MeasurableSet[𝒢 c] D → D ⊆ {ω | R.cnt t ω = c ∧ R.act t ω = a} →
    ((c a : ℝ≥0∞) + 1) * ∫⁻ ω in D, Δ a ω ∂μ ≤ κ * (((c b : ℝ≥0∞) + 1) * ∫⁻ ω in D, Δ b ω ∂μ)

lemma Balanced.event {R : Run 𝒢 N} {κ : ℝ≥0∞} (hR : R.Balanced μ Δ κ) (h𝒢 : Monotone 𝒢) (hle : ∀ c, 𝒢 c ≤ mΩ) (hΔ : ∀ a, Measurable (Δ a))
    (O : Run 𝒢 N) {t : ℕ} (ht : t < N) (c : A → ℕ) (a : A) (s : Finset A) :
    ∀ D, MeasurableSet[𝒢 c] D → D ⊆ {ω | R.cnt t ω = c ∧ R.act t ω = a} → (∀ ω ∈ D, ∃ b ∈ s, ω ∈ O.beyond c b) →
      ((c a : ℝ≥0∞) + 1) * ∫⁻ ω in D, Δ a ω ∂μ ≤ κ * ∫⁻ ω in D, O.cost Δ N ω ∂μ := by
  induction s using Finset.induction_on with
  | empty =>
    intro D _ _ h
    have : D = ∅ := Set.eq_empty_of_forall_notMem fun ω hω => by obtain ⟨b, hb, -⟩ := h ω hω; simp at hb
    simp [this]
  | insert b s _ ih =>
    intro D mD hD h
    have mb := O.beyond_meas h𝒢 c b
    have m1 : MeasurableSet[𝒢 c] (D ∩ O.beyond c b) := @MeasurableSet.inter _ (𝒢 c) _ _ mD mb
    have m2 : MeasurableSet[𝒢 c] (D \ O.beyond c b) := @MeasurableSet.diff _ (𝒢 c) _ _ mD mb
    have h2 := ih _ m2 (Set.diff_subset.trans hD) fun ω hω => by
      obtain ⟨b', hb', h'⟩ := h ω hω.1
      rcases Finset.mem_insert.1 hb' with rfl | hb'
      · exact absurd h' hω.2
      · exact ⟨b', hb', h'⟩
    have h1 : ((c a : ℝ≥0∞) + 1) * ∫⁻ ω in D ∩ O.beyond c b, Δ a ω ∂μ ≤ κ * ∫⁻ ω in D ∩ O.beyond c b, O.cost Δ N ω ∂μ := by
      refine (hR t ht c a b _ m1 (Set.inter_subset_left.trans hD)).trans (mul_le_mul_right ?_ _)
      rw [← lintegral_const_mul _ (hΔ b)]
      exact setLIntegral_mono' (hle c _ m1) fun ω hω => O.beyond_le Δ hω.2
    rw [← lintegral_inter_add_diff (Δ a) D (hle c _ mb), ← lintegral_inter_add_diff (O.cost Δ N) D (hle c _ mb), mul_add, mul_add]
    exact add_le_add h1 h2
lemma Balanced.once {R : Run 𝒢 N} {κ : ℝ≥0∞} (hR : R.Balanced μ Δ κ) (h𝒢 : Monotone 𝒢) (hle : ∀ c, 𝒢 c ≤ mΩ) (hΔ : ∀ a, Measurable (Δ a))
    (O : Run 𝒢 N) {t : ℕ} (ht : t < N) : ∫⁻ ω, Δ (R.act t ω) ω ∂μ ≤ ∫⁻ ω, κ * (R.wt t ω * O.cost Δ N ω) ∂μ := by
  refine lintegral_le_of_pieces (S := fun i : (A → ℕ) × A => {ω | R.cnt t ω = i.1 ∧ R.act t ω = i.2}) (fun i => hle _ _ (R.adapted t ht i.1 i.2))
    (fun i j hij => Set.disjoint_left.2 fun ω h1 h2 => hij (Prod.ext (h1.1.symm.trans h2.1) (h1.2.symm.trans h2.2)))
    (Set.eq_univ_of_forall fun ω => Set.mem_iUnion.2 ⟨(_, _), rfl, rfl⟩) ?_
  rintro ⟨c, a⟩
  have mS := R.adapted t ht c a
  have e1 : ∫⁻ ω in {ω | R.cnt t ω = c ∧ R.act t ω = a}, Δ (R.act t ω) ω ∂μ = ∫⁻ ω in {ω | R.cnt t ω = c ∧ R.act t ω = a}, Δ a ω ∂μ :=
    setLIntegral_congr_fun (hle c _ mS) fun ω hω => by rw [hω.2]
  have e2 : ∫⁻ ω in {ω | R.cnt t ω = c ∧ R.act t ω = a}, κ * (R.wt t ω * O.cost Δ N ω) ∂μ =
      ∫⁻ ω in {ω | R.cnt t ω = c ∧ R.act t ω = a}, κ * (((c a : ℝ≥0∞) + 1)⁻¹ * O.cost Δ N ω) ∂μ :=
    setLIntegral_congr_fun (hle c _ mS) fun ω hω => by rw [wt, hω.2, hω.1]
  refine e1.trans_le (le_trans ?_ e2.ge)
  by_cases hc : ∑ a, c a = t
  · have h := hR.event h𝒢 hle hΔ O ht c a Finset.univ _ mS subset_rfl fun ω _ => by
      obtain ⟨b, hb⟩ := O.exceeds (c := c) (by omega) ω; exact ⟨b, Finset.mem_univ _, hb⟩
    have h0 : ((c a : ℝ≥0∞) + 1) ≠ 0 := by simp
    have h1 : ((c a : ℝ≥0∞) + 1) ≠ ∞ := by simp
    rw [lintegral_const_mul _ ((O.cost_meas hle hΔ).const_mul _), lintegral_const_mul _ (O.cost_meas hle hΔ), mul_left_comm]
    calc ∫⁻ ω in {ω | R.cnt t ω = c ∧ R.act t ω = a}, Δ a ω ∂μ
        = ((c a : ℝ≥0∞) + 1)⁻¹ * (((c a : ℝ≥0∞) + 1) * ∫⁻ ω in {ω | R.cnt t ω = c ∧ R.act t ω = a}, Δ a ω ∂μ) := by
          rw [← mul_assoc, ENNReal.inv_mul_cancel h0 h1, one_mul]
      _ ≤ _ := mul_le_mul_right h _
  · have : {ω | R.cnt t ω = c ∧ R.act t ω = a} = ∅ := Set.eq_empty_of_forall_notMem fun ω hω => hc (hω.1 ▸ R.sum_cnt t ω)
    simp [this]
end Run

/-- **Balanced losses are within `|A| (1 + log N)` of any other way of trying.** `Δ a` is what a try of `a` loses. The rule `R` always tries
a behaviour whose expected loss times one more than its count is, given the outcomes so far, at most `κ` times that of every other. Then it loses
at most `κ |A| (1 + log N)` times what any run `O` loses. Nothing is assumed of the prior, the noise, or what one outcome tells about others. -/
theorem balanced_le (h𝒢 : Monotone 𝒢) (hle : ∀ c, 𝒢 c ≤ mΩ) {Δ : A → Ω → ℝ≥0∞} (hΔ : ∀ a, Measurable (Δ a)) {R : Run 𝒢 N} (O : Run 𝒢 N)
    {κ : ℝ≥0∞} (hR : R.Balanced μ Δ κ) (hN : 1 ≤ N) :
    ∫⁻ ω, R.cost Δ N ω ∂μ ≤ κ * ENNReal.ofReal (Fintype.card A * (1 + Real.log N)) * ∫⁻ ω, O.cost Δ N ω ∂μ := by
  have mO := O.cost_meas hle hΔ
  have h1 : ∫⁻ ω, R.cost Δ N ω ∂μ = ∑ t ∈ Finset.range N, ∫⁻ ω, Δ (R.act t ω) ω ∂μ :=
    lintegral_finsetSum' _ fun t ht => (R.act_cost_meas hle hΔ (Finset.mem_range.1 ht)).aemeasurable
  have h2 : ∑ t ∈ Finset.range N, ∫⁻ ω, κ * (R.wt t ω * O.cost Δ N ω) ∂μ = ∫⁻ ω, ∑ t ∈ Finset.range N, κ * (R.wt t ω * O.cost Δ N ω) ∂μ :=
    (lintegral_finsetSum' _ fun t ht => (((R.wt_meas hle (Finset.mem_range.1 ht)).mul mO).const_mul _).aemeasurable).symm
  rw [h1, ← lintegral_const_mul _ mO]
  refine (Finset.sum_le_sum fun t ht => hR.once h𝒢 hle hΔ O (Finset.mem_range.1 ht)).trans (h2.trans_le (lintegral_mono fun ω => ?_))
  rw [← Finset.mul_sum, ← Finset.sum_mul, ← mul_assoc]
  exact mul_le_mul_left (mul_le_mul_right (R.sum_wt_le hN ω) _) _

end Streams
end Bamdp
#print axioms Bamdp.balanced_le
