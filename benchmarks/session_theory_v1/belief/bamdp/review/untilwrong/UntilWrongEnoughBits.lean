import Mathlib.Probability.Distributions.Gaussian.Fernique
import BamdpEnoughBits
import BamdpOwnAnyWays

/-!
# A reading of `BamdpEnoughBits`

In short. The theorems there are true as written. Three of its limits can go, and one bound is nearer to the truth than said.

1. **The counts give way when the ways are a continuum** (`any_ways_enough`, `any_ways_near`, `runner_near`). A body in episodes with known moves, its ways any compact set, chances, keys and fares continuous, `L` pays seen in an episode through normal noise, `k` hidden numbers believed normal, with any mean and doubt, not cut off. `k + k²` whole numbers, sums of pays times keys and of products of keys, none beyond `C N² (1 + log N)`, stand within `e²` of the best agent with the whole record, and `C / N`. So about `(k + k²) (2 log₂ N + log₂ (1 + log N) + C')` bits, and whoever goes by the equation on them is within one log. `C` is of the body and the belief, and isn't written out. The products of two keys are held twice; `k (k + 3) / 2` numbers do, by hand.
   * *The ways are thinned out in the proof only*: finitely many ways stand for all (`net`), and whoever has the whole record is copied there, living the near way and taking what it is shown for what the other would have been shown (`near_full`). How many isn't asked, as the state doesn't count them.
   * *The worlds are cut off in the proof only*, at `√(1 + log N)` times a number of the belief; beyond it is a chance of `N⁻⁴` at most (`cut_off`). Any belief will do for which `exp (a |w|²)` has a mean for some `a > 0`.
   * *A runner* (`runner_near`): acts from any compact set, each by all that went before in the episode; kicks from finitely many, of known chance.
2. **One state space and one agent for all `N`** (`one_for_all`), where the hidden numbers are bounded. The states are a clock and `k + k²` whole numbers, the grid finer as `1 / m²`; the factors make `e` in all, however long the life (`finer_sum`). What keeps it a small memory is a rule for the writes (`Slow`): the clock goes on by one, and what is written grows by no more than the episode showed. After `m` episodes no number is beyond `(p + 1)² (m + 1)² (m + Σ what was shown)` (`slow_small`): about `3 log₂ m` bits each. Nothing is added to the factor. With all writes allowed, states without bound would say nothing: the whole record can be coded in one whole number.
3. **`d` bits are needed in the body of 3, not `.18 d`** (`short_fails`): for each share `a` there is an `ε` of `a` alone, such that with no more than `2 ^ ((1 - a) d)` states every agent loses `ε` in each episode, for all `d`, `β`, `N`. So between `d` and `d + log log N` the count alone is open.
4. **Roundings add up in the sum and stay as they are in the mean** (`off_by`, `never_moves`): `m` of them are off by `m δ / 2` at most, and by `m` times almost `δ / 2` in the record where each answer is less than half a step. New answers don't wash them out: an old rounding weighs as an old answer does.

## What isn't here

* One agent for all `N` from a normal belief: the cut grows with `N` there, so a grid that is fine enough at the start for every `N` isn't had this way.
* That fewer bits won't do for a runner: `log₂ N` a number, not two, may be enough if roundings are drawn, so that they add up as a walk does. By hand, not proven.
* The critic is a function of the law of world and state, as in `BamdpOneEquation`; how it is found isn't treated. In 1 the states are cut for `N`, and so is the agent's program, though its rule doesn't name `N`.
* Kicks from a continuum; moves that aren't known.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace EnoughBits
open OneLineMemory OneEquation
namespace Checks

/-! ## A body beside another with fewer ways -/

section Beside
universe v
variable {W U D : Type*} {O H S : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace D] [MeasurableSpace O] [MeasurableSpace H] [MeasurableSpace S]
variable {B : Body W U O} {B' : Body W D O} {A : Set W} {c d c₁ d₁ ε M t : ℝ≥0∞} {near : U → D}

/-- On the worlds `A` the law `μ'` puts at most `c` times on anything that `μ` puts on it, and `d`. -/
def Near (A : Set W) (c d : ℝ≥0∞) (μ μ' : Measure (W × H)) : Prop :=
  ∀ F : W × H → ℝ≥0∞, Measurable F → ∀ K, (∀ x, F x ≤ K) → (∀ x, x.1 ∉ A → F x = 0) → ∫⁻ x, F x ∂μ' ≤ c * ∫⁻ x, F x ∂μ + K * d

variable (mn : Measurable near) (hl : ∀ w ∈ A, ∀ u, B'.lack (w, near u) ≤ B.lack (w, u) + ε)
  (hs : ∀ w ∈ A, ∀ u, ∀ F : O → ℝ≥0∞, Measurable F → ∀ K, (∀ o, F o ≤ K) → ∫⁻ o, F o ∂B'.see (w, near u) ≤ c₁ * ∫⁻ o, F o ∂B.see (w, u) + K * d₁)
  (c1 : c₁ ≠ ⊤)

include hs c1 in
lemma near_told {μ μ' : Measure (W × H)} [IsProbabilityMeasure μ] [IsProbabilityMeasure μ'] (h : Near A c d μ μ') (u : Rule H U) :
    Near A (c * c₁) (c₁ * d + d₁) (told B μ u) (told B' μ' ⟨near ∘ u.1, mn.comp u.2⟩) := by
  intro F hF K hK h0
  rw [lint_told _ _ hF, lint_told _ _ hF]
  have mG : Measurable fun x : W × H => ∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) :=
    Measurable.lintegral_kernel_prod_right' (κ := B.see.comap _ (way_meas u)) (f := fun q : (W × H) × O => F (q.1.1, (q.1.2, q.2))) (by fun_prop)
  have hG := h _ mG K (fun x => (lintegral_mono fun o => hK _).trans (by rw [lintegral_const, measure_univ, mul_one])) (fun x hx => by
    simp only [h0 (x.1, _) hx, lintegral_zero])
  calc _ ≤ ∫⁻ x, (c₁ * ∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) + K * d₁) ∂μ' := lintegral_mono fun x => by
        by_cases hx : x.1 ∈ A
        · exact hs _ hx _ _ (hF.comp (by fun_prop)) K fun o => hK _
        · simp only [h0 (x.1, _) hx, lintegral_zero]; exact zero_le
    _ = c₁ * ∫⁻ x, ∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) ∂μ' + K * d₁ := by
        rw [lintegral_add_right _ measurable_const, lintegral_const_mul' _ _ c1, lintegral_const, measure_univ, mul_one]
    _ ≤ c₁ * (c * ∫⁻ x, ∫⁻ o, F (x.1, (x.2, o)) ∂B.see (x.1, u.1 x.2) ∂μ + K * d) + K * d₁ := by gcongr
    _ = _ := by ring

include hl in
lemma near_lacks (mA : MeasurableSet A) (hM : ∀ x, B'.lack x ≤ M) (hA : ∀ w ∈ A, ∀ u, B.lack (w, u) ≤ M) {μ μ' : Measure (W × H)} [IsProbabilityMeasure μ] [IsProbabilityMeasure μ'] (h : Near A c d μ μ') (ht : μ' (Prod.fst ⁻¹' Aᶜ) ≤ t) (u : Rule H U) :
    lacks B' μ' ⟨near ∘ u.1, mn.comp u.2⟩ ≤ c * lacks B μ u + (M * d + ε + M * t) := by
  have mP : MeasurableSet (Prod.fst ⁻¹' A : Set (W × H)) := measurable_fst mA
  have m1 : Measurable fun x : W × H => B.lack (x.1, u.1 x.2) := B.meas.comp (way_meas u)
  have h1 := h ((Prod.fst ⁻¹' A : Set (W × H)).indicator fun x => B.lack (x.1, u.1 x.2)) (m1.indicator mP) M
    (fun x => by
      by_cases hx : x.1 ∈ A
      · rw [Set.indicator_of_mem (by exact hx)]; exact hA _ hx _
      · rw [Set.indicator_of_notMem (by exact hx)]; exact zero_le) (fun x hx => Set.indicator_of_notMem (by exact hx) _)
  calc _ ≤ ∫⁻ x, ((Prod.fst ⁻¹' A : Set (W × H)).indicator (fun x => B.lack (x.1, u.1 x.2)) x + (ε + (Prod.fst ⁻¹' Aᶜ : Set (W × H)).indicator (fun _ => M) x)) ∂μ' := lintegral_mono fun x => by
        by_cases hx : x.1 ∈ A
        · rw [Set.indicator_of_mem (by exact hx), Set.indicator_of_notMem (by exact fun h => h hx), add_zero]; exact hl _ hx _
        · rw [Set.indicator_of_notMem (by exact hx), Set.indicator_of_mem (by exact hx), zero_add]; exact (hM _).trans le_add_self
    _ = ∫⁻ x, (Prod.fst ⁻¹' A : Set (W × H)).indicator (fun x => B.lack (x.1, u.1 x.2)) x ∂μ' + (ε + M * μ' (Prod.fst ⁻¹' Aᶜ)) := by
        rw [lintegral_add_left (m1.indicator mP), lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one, lintegral_indicator_const (measurable_fst mA.compl)]
    _ ≤ (c * ∫⁻ x, B.lack (x.1, u.1 x.2) ∂μ + M * d) + (ε + M * t) := by
        gcongr
        refine h1.trans ?_
        gcongr
        exact Set.indicator_le_self _ _ _
    _ = _ := by rw [lacks]; ring

include hl hs mn in
/-- **Whoever has the whole record of the body with all ways is copied in the body with few**: it lives the near way and takes what it is shown for what the other would have been shown. -/
theorem near_full (mA : MeasurableSet A) (c1' : 1 ≤ c₁) (c1 : c₁ ≠ ⊤) (hM : ∀ x, B'.lack x ≤ M) (hA : ∀ w ∈ A, ∀ u, B.lack (w, u) ≤ M) [Nonempty U] (n : ℕ) :
    ∀ {H : Type v} [MeasurableSpace H] {c d : ℝ≥0∞}, 1 ≤ c → c ≠ ⊤ → ∀ (μ μ' : Measure (W × H)) [IsProbabilityMeasure μ] [IsProbabilityMeasure μ'], Near A c d μ μ' → μ' (Prod.fst ⁻¹' Aᶜ) ≤ t →
      full B' n μ' ≤ c * c₁ ^ n * full B n μ + n * (M * (c₁ ^ n * (d + n * d₁)) + ε + M * t) := by
  induction n with
  | zero => intro H _ c d _ _ μ μ' _ _ _ _; simp [full]
  | succ n ih =>
    intro H _ c d c0 ct μ μ' _ _ h ht
    have hn : Nonempty (Rule H U) := ⟨⟨fun _ => Classical.arbitrary U, measurable_const⟩⟩
    rw [full, full, ENNReal.mul_iInf_of_ne (zero_lt_one.trans_le (one_le_mul c0 (one_le_pow₀ c1'))).ne' (by finiteness), ENNReal.iInf_add]
    refine le_iInf fun u => (iInf_le _ ⟨near ∘ u.1, mn.comp u.2⟩).trans ?_
    have ht' : (told B' μ' ⟨near ∘ u.1, mn.comp u.2⟩) (Prod.fst ⁻¹' Aᶜ) ≤ t := by
      have := told_fst (B := B') μ' ⟨near ∘ u.1, mn.comp u.2⟩ (⟨id, measurable_id⟩ : Rule (H × O) (H × O))
      have e : (told B' μ' ⟨near ∘ u.1, mn.comp u.2⟩) (Prod.fst ⁻¹' Aᶜ) = μ' (Prod.fst ⁻¹' Aᶜ) := by
        rw [← Measure.map_apply measurable_fst mA.compl, ← Measure.map_apply measurable_fst mA.compl, ← this]
        congr 2
        rw [left]; exact Measure.map_id.symm
      rw [e]; exact ht
    refine (add_le_add (near_lacks mn hl mA hM hA h ht u) (ih (one_le_mul c0 c1') (by finiteness) _ _ (near_told mn hs c1 h u) ht')).trans ?_
    have p1 : 1 ≤ c₁ ^ (n + 1) := one_le_pow₀ c1'
    set l := lacks B μ u
    set f := full B n (told B μ u)
    calc _ ≤ c * c₁ ^ (n + 1) * l + (M * (c₁ ^ (n + 1) * (d + (n + 1) * d₁)) + ε + M * t) + (c * c₁ * c₁ ^ n * f + n * (M * (c₁ ^ (n + 1) * (d + (n + 1) * d₁)) + ε + M * t)) := by
          have q1 : c * l ≤ c * c₁ ^ (n + 1) * l := by rw [mul_assoc]; exact mul_le_mul_right (le_mul_of_one_le_left' p1) _
          have q2 : d ≤ c₁ ^ (n + 1) * (d + (n + 1) * d₁) := le_self_add.trans (le_mul_of_one_le_left' p1)
          have q3 : c₁ ^ n * (c₁ * d + d₁ + n * d₁) ≤ c₁ ^ (n + 1) * (d + (n + 1) * d₁) := by
            calc _ = c₁ ^ (n + 1) * d + c₁ ^ n * ((n + 1) * d₁) := by ring
              _ ≤ c₁ ^ (n + 1) * d + c₁ ^ (n + 1) * ((n + 1) * d₁) := by gcongr; exact n.le_succ
              _ = _ := by ring
          gcongr
      _ = _ := by push_cast; ring

/-- An agent for the body with few ways, in the body with all. -/
def through {way : D → U} (mw : Measurable way) (act : ℕ → Rule S D) : ℕ → Rule S U := fun m => ⟨way ∘ (act m).1, mw.comp (act m).2⟩

/-- It loses no more there than where it was made for, and what may be lost in the worlds that were cut off. -/
theorem loses_through {way : D → U} (mw : Measurable way) (mA : MeasurableSet A) (hl : ∀ w ∈ A, ∀ x, B.lack (w, way x) = B'.lack (w, x)) (hs : ∀ w ∈ A, ∀ x, B.see (w, way x) = B'.see (w, x))
    {Λ : W → ℝ≥0∞} (hΛ : ∀ w u, B.lack (w, u) ≤ Λ w) {π : Measure W} [IsProbabilityMeasure π] (s₀ : S) (act : ℕ → Rule S D) (wr : ℕ → Rule (S × O) S) (N : ℕ) :
    loses B (blank π s₀) (through mw act) wr N ≤ loses B' (blank π s₀) act wr N + N * ∫⁻ w in Aᶜ, Λ w ∂π := by
  have same : ∀ w ∈ A, ∀ n m s, toGo B (through mw act) wr n m (w, s) = toGo B' act wr n m (w, s) := fun w hw n => by
    induction n with
    | zero => intro m s; rfl
    | succ n ih =>
      intro m s
      rw [toGo, toGo]
      change B.lack (w, way ((act m).1 s)) + ∫⁻ o, _ ∂B.see (w, way ((act m).1 s)) = _
      rw [hl w hw, hs w hw]
      simp only [ih]
  have most : ∀ w n m s, toGo B (through mw act) wr n m (w, s) ≤ n * Λ w := fun w n => by
    induction n with
    | zero => intro m s; simp [toGo]
    | succ n ih =>
      intro m s
      calc _ ≤ Λ w + ∫⁻ _, n * Λ w ∂B.see (w, ((through mw act) m).1 s) := add_le_add (hΛ _ _) (lintegral_mono fun o => ih _ _)
        _ = _ := by rw [lintegral_const, measure_univ]; push_cast; ring
  rw [loses_toGo, loses_toGo, ← lintegral_add_compl _ mA]
  refine add_le_add ?_ ((lintegral_mono fun w => most w N 0 s₀).trans (lintegral_const_mul' _ _ (by finiteness)).le)
  exact (setLIntegral_congr_fun mA fun w hw => same w hw N 0 s₀).trans_le (setLIntegral_le_lintegral _ _)
end Beside

/-! ## Numbers on a grid, chances of the way's own -/

section Numbers
variable {W U : Type*} {O ι : Type} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [Fintype ι]
variable {B : Body W U O} {π : Measure W} {ρ : Measure O} {lik : W × U × O → ℝ≥0∞}
variable [Finite U] [Nonempty U] [MeasurableSingletonClass U] [IsProbabilityMeasure π] [SFinite ρ]

/-- `numbers`, where a way may also have chances `g` of its own that say nothing of the world, and may be zero. -/
theorem numbers_own (hl : Measurable lik) (hs : ∀ w u, B.see (w, u) = ρ.withDensity fun o => lik (w, u, o)) (N : ℕ)
    {φ : ι → W → ℝ} (mφ : ∀ i, Measurable (φ i)) (φ1 : ∀ i w, |φ i w| ≤ 1) {T : ι → U → O → ℝ} (mT : ∀ i u, Measurable (T i u)) {g : U → O → ℝ≥0∞} (gt : ∀ u o, g u o ≠ ⊤)
    (hlik : ∀ w u o, lik (w, u, o) = g u o * ENNReal.ofReal (Real.exp (∑ i, φ i w * T i u o)))
    (bad : U → Set O) (mbad : ∀ u, MeasurableSet (bad u)) {β M : ℝ≥0∞} (hβ : ∀ w u, B.see (w, u) (bad u) ≤ β) (hM : ∀ x, B.lack x ≤ M)
    {R δ : ℝ} (δ0 : 0 < δ) (hT : ∀ i u o, o ∉ bad u → |T i u o| ≤ R) {q : ℕ} (hq : R / δ + 1 ≤ q) :
    ∃ act wr, loses B (blank π (zero (N * q) : ι → Grid (N * q))) act wr N ≤ ENNReal.ofReal (Real.exp (N * (Fintype.card ι * δ))) * (full B N (blank π (zero (N * q) : ι → Grid (N * q))) + N * N * (β * M)) := by
  set p : ℝ := (Fintype.card ι : ℝ) with hp
  have Z0 : (-((N * q : ℕ) : ℤ)) ≤ (N * q : ℕ) := by have : (0 : ℤ) ≤ (N * q : ℕ) := Int.natCast_nonneg _
                                                     omega
  let l : ℕ → (ι → Grid (N * q)) → W → ℝ≥0∞ := fun _ s w => ENNReal.ofReal (Real.exp (∑ i, φ i w * (δ * (s i : ℤ))))
  let up : ℕ → (ι → Grid (N * q)) → U → O → (ι → Grid (N * q)) := fun _ s u o i => Set.projIcc _ _ Z0 ((s i : ℤ) + round (T i u o / δ))
  have c1 : 1 ≤ ENNReal.ofReal (Real.exp (p * δ)) := by
    rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.one_le_exp (by positivity))
  obtain ⟨act, wr, h⟩ := claims (B := B) (π := π) hl hs N (s₀ := (zero (N * q) : ι → Grid (N * q))) l (fun _ s => by
      have : Measurable fun w => ∑ i, φ i w * (δ * (s i : ℤ)) := Finset.measurable_sum _ fun i _ => (mφ i).mul_const _
      exact (Real.measurable_exp.comp this).ennreal_ofReal) (by funext w; simp [l, zero]) up (fun _ s u => Measurable.of_eval fun i => by
      have h1 : Measurable fun o => round (T i u o / δ) := by
        have : (fun o => round (T i u o / δ)) = fun o => ⌊T i u o / δ + 1 / 2⌋ := by funext o; exact round_eq _
        rw [this]; exact floor_meas.comp (((mT i u).div_const δ).add_const _)
      exact (Measurable.of_discrete (f := fun k : ℤ => Set.projIcc _ _ Z0 ((s i : ℤ) + k))).comp h1)
    (fun m s => ∀ i, |(s i : ℤ)| ≤ m * q) (by simp [zero]) bad mbad hβ hM c1 ENNReal.ofReal_ne_top (by
      intro m hm s u o hI ho
      have r1 : ∀ i, |round (T i u o / δ)| ≤ (q : ℤ) := fun i => by
        have a1 := abs_sub_round (T i u o / δ)
        have a2 : |T i u o / δ| ≤ R / δ := by rw [abs_div, abs_of_pos δ0]; exact div_le_div_of_nonneg_right (hT i u o ho) δ0.le
        have a3 : |(round (T i u o / δ) : ℝ)| ≤ q := by
          rw [abs_le] at *; constructor <;> linarith [a1.1, a1.2, a2.1, a2.2]
        exact_mod_cast a3
      have s1 : ∀ i, |(s i : ℤ) + round (T i u o / δ)| ≤ (m + 1 : ℕ) * q := fun i => by
        refine (abs_add_le _ _).trans ((add_le_add (hI i) (r1 i)).trans (le_of_eq ?_)); push_cast; ring
      have s2 : ∀ i, ((up m s u o i : Grid (N * q)) : ℤ) = (s i : ℤ) + round (T i u o / δ) := fun i => by
        have : ((m + 1 : ℕ) : ℤ) * q ≤ (N * q : ℕ) := by exact_mod_cast Nat.mul_le_mul_right q hm
        have h3 := abs_le.1 ((s1 i).trans this)
        exact congrArg Subtype.val (Set.projIcc_of_mem Z0 h3)
      have near : ∀ w, |∑ i, φ i w * (δ * (up m s u o i : ℤ)) - (∑ i, φ i w * (δ * (s i : ℤ)) + ∑ i, φ i w * T i u o)| ≤ p * (δ / 2) := fun w => by
        rw [← sum_add_distrib, ← sum_sub_distrib]
        refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ (δ / 2) fun i _ => ?_).trans (by rw [nsmul_eq_mul]; rfl))
        rw [s2 i]
        have e1 : φ i w * (δ * (((s i : ℤ) + round (T i u o / δ) : ℤ) : ℝ)) - (φ i w * (δ * (s i : ℤ)) + φ i w * T i u o) = φ i w * (δ * (round (T i u o / δ) - T i u o / δ)) := by
          push_cast; field_simp; ring
        rw [e1, abs_mul, abs_mul, abs_of_pos δ0, abs_sub_comm]
        calc _ ≤ 1 * (δ * (1 / 2)) := by gcongr; exacts [φ1 i w, abs_sub_round _]
          _ = _ := by ring
      refine ⟨fun i => by rw [s2 i]; exact s1 i, g u o * ENNReal.ofReal (Real.exp (p * (δ / 2))), ENNReal.mul_ne_top (gt u o) ENNReal.ofReal_ne_top, fun w => ?_, fun w => ?_⟩
      · rw [hlik]; simp only [l]
        rw [mul_left_comm, mul_assoc]
        refine mul_le_mul_right ?_ _
        rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add, ← Real.exp_add]
        refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
        have h1 := (abs_le.1 (near w)).1
        linarith
      · rw [hlik]; simp only [l]
        rw [mul_left_comm _ (g u o), mul_left_comm _ (g u o), mul_assoc]
        refine mul_le_mul_right ?_ _
        rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add, ← Real.exp_add, ← Real.exp_add]
        refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
        have h1 := (abs_le.1 (near w)).2
        linarith)
  refine ⟨act, wr, h.trans (le_of_eq ?_)⟩
  rw [← ENNReal.ofReal_pow (Real.exp_nonneg _), ← Real.exp_natCast_mul]
  exact (mul_add _ _ _).symm
end Numbers

/-! ## Ways from a continuum -/

section Compact
variable {U Z J : Type*} [TopologicalSpace U] [CompactSpace U] [Nonempty U] [MeasurableSpace U] [OpensMeasurableSpace U] [TopologicalSpace Z] [Finite J]

/-- **Finitely many ways stand for all**, as near as one likes in finitely many respects, over a compact set of circumstances. How many isn't asked: the ways aren't counted in the state. -/
lemma net {f : J → U × Z → ℝ} (hf : ∀ j, Continuous (f j)) {K : Set Z} (hK : IsCompact K) {τ : ℝ} (hτ : 0 < τ) :
    ∃ (n : ℕ) (way : Fin (n + 1) → U) (near : U → Fin (n + 1)), Measurable near ∧ ∀ j, ∀ u, ∀ z ∈ K, |f j (way (near u), z) - f j (u, z)| < τ := by
  have loc : ∀ u₀ : U, ∃ V : Set U, IsOpen V ∧ u₀ ∈ V ∧ ∀ u ∈ V, ∀ z ∈ K, ∀ j, |f j (u₀, z) - f j (u, z)| < τ := fun u₀ => by
    have op : IsOpen (⋂ j, {q : U × Z | |f j (u₀, q.2) - f j q| < τ}) := isOpen_iInter_of_finite fun j =>
      isOpen_lt (((hf j).comp (by fun_prop)).sub (hf j)).abs continuous_const
    obtain ⟨V, V', oV, -, h1, h2, h3⟩ := generalized_tube_lemma (isCompact_singleton (x := u₀)) hK op (by
      rintro ⟨u, z⟩ ⟨hu, -⟩
      obtain rfl : u = u₀ := hu
      exact Set.mem_iInter.2 fun j => by simpa using hτ)
    exact ⟨V, oV, h1 rfl, fun u hu z hz j => Set.mem_iInter.1 (h3 (Set.mk_mem_prod hu (h2 hz))) j⟩
  choose V oV mV hV using loc
  obtain ⟨t, -, ht⟩ := isCompact_univ.elim_nhds_subcover V fun u _ => (oV u).mem_nhds (mV u)
  have t0 : 0 < t.card := by
    obtain ⟨u⟩ := ‹Nonempty U›
    obtain ⟨x, hx, -⟩ := Set.mem_iUnion₂.1 (ht (Set.mem_univ u))
    exact Finset.card_pos.2 ⟨x, hx⟩
  let c : ℕ → U := fun i => if h : i < t.card then (t.equivFin.symm ⟨i, h⟩ : U) else Classical.arbitrary U
  have all : ∀ u, ∃ i, u ∈ V (c i) ∧ i < t.card := fun u => by
    obtain ⟨x, hx, h⟩ := Set.mem_iUnion₂.1 (ht (Set.mem_univ u))
    refine ⟨t.equivFin ⟨x, hx⟩, ?_, (t.equivFin ⟨x, hx⟩).2⟩
    simpa [c] using h
  classical
  let i : U → ℕ := fun u => Nat.find (all u)
  have mi : Measurable i := measurable_find all fun j => ((oV (c j)).measurableSet).inter (MeasurableSet.const _)
  obtain ⟨n, hn⟩ : ∃ n, t.card = n + 1 := ⟨t.card - 1, by omega⟩
  have il : ∀ u, i u < n + 1 := fun u => hn ▸ (Nat.find_spec (all u)).2
  refine ⟨n, fun j => c j, fun u => ⟨i u, il u⟩, measurable_to_countable' fun x => (by
      have : (fun u => (⟨i u, il u⟩ : Fin (n + 1))) ⁻¹' {x} = i ⁻¹' {(x : ℕ)} := by ext u; simp [Fin.ext_iff]
      rw [this]; exact mi (measurableSet_singleton _)), fun j u z hz => hV _ u (Nat.find_spec (all u)).1 z hz j⟩
end Compact

/-! ## Answers with normal noise, several in an episode -/

section Noise
variable {v : ℝ≥0}

lemma density (hv : v ≠ 0) (m : ℝ) : gaussianReal m v = (gaussianReal 0 v).withDensity fun y => ENNReal.ofReal (Real.exp ((m * y - m ^ 2 / 2) / v)) := by
  have v0 : (v : ℝ) ≠ 0 := by exact_mod_cast hv
  rw [gaussianReal_of_var_ne_zero _ hv, gaussianReal_of_var_ne_zero _ hv, ← withDensity_mul _ (measurable_gaussianPDF _ _) (by fun_prop)]
  congr 1
  funext y
  simp only [Pi.mul_apply, gaussianPDF, gaussianPDFReal]
  rw [← ENNReal.ofReal_mul (by positivity), mul_assoc (√_)⁻¹ (Real.exp _) (Real.exp _), ← Real.exp_add]
  congr 3
  field_simp; ring

lemma pi_density {L : ℕ} (ρ : Measure ℝ) [IsProbabilityMeasure ρ] {f : Fin L → ℝ → ℝ≥0∞} (mf : ∀ l, Measurable (f l)) [∀ l, IsProbabilityMeasure (ρ.withDensity (f l))] :
    Measure.pi (fun l => ρ.withDensity (f l)) = (Measure.pi fun _ : Fin L => ρ).withDensity fun y => ∏ l, f l (y l) := by
  refine Measure.pi_eq fun s hs => ?_
  have f0 : ∀ l, Measurable ((s l).indicator (f l)) := fun l => (mf l).indicator (hs l)
  have ms : MeasurableSet (Set.univ.pi s) := MeasurableSet.univ_pi hs
  have e : (Set.univ.pi s).indicator (fun y : Fin L → ℝ => ∏ l, f l (y l)) = fun y => ∏ l, (s l).indicator (f l) (y l) := by
    funext y
    by_cases h : y ∈ Set.univ.pi s
    · rw [Set.indicator_of_mem h]
      exact prod_congr rfl fun l _ => (Set.indicator_of_mem (h l trivial) (f := f l)).symm
    · rw [Set.indicator_of_notMem h]
      obtain ⟨l, hl⟩ : ∃ l, y l ∉ s l := by simpa [Set.mem_pi] using h
      exact (prod_eq_zero (mem_univ l) (Set.indicator_of_notMem hl _)).symm
  have ind : iIndepFun (fun (l : Fin L) (y : Fin L → ℝ) => (s l).indicator (f l) (y l)) (Measure.pi fun _ : Fin L => ρ) := iIndepFun_pi fun l => (f0 l).aemeasurable
  have h := lintegral_prod_eq_prod_lintegral_of_indepFun univ _ ind fun l => (f0 l).comp (measurable_pi_apply l)
  have a := (withDensity_apply (μ := Measure.pi fun _ : Fin L => ρ) (fun y : Fin L → ℝ => ∏ l, f l (y l)) ms).trans (lintegral_indicator (μ := Measure.pi fun _ : Fin L => ρ) ms (fun y : Fin L → ℝ => ∏ l, f l (y l))).symm
  refine (a.trans ((lintegral_congr fun y => congrFun e y).trans h)).trans ?_
  refine prod_congr rfl fun l _ => ?_
  rw [withDensity_apply _ (hs l), ← lintegral_indicator (hs l)]
  exact (measurePreserving_eval (fun _ : Fin L => ρ) l).lintegral_comp (f0 l)

lemma densities {L : ℕ} (hv : v ≠ 0) (m : Fin L → ℝ) : Measure.pi (fun l => gaussianReal (m l) v) = (Measure.pi fun _ : Fin L => gaussianReal 0 v).withDensity fun y => ENNReal.ofReal (Real.exp (∑ l, (m l * y l - m l ^ 2 / 2) / v)) := by
  have p1 : ∀ l, IsProbabilityMeasure ((gaussianReal 0 v).withDensity fun y => ENNReal.ofReal (Real.exp ((m l * y - m l ^ 2 / 2) / v))) := fun l => by rw [← density hv]; infer_instance
  have h := pi_density (gaussianReal 0 v) (f := fun l y => ENNReal.ofReal (Real.exp ((m l * y - m l ^ 2 / 2) / v))) fun l => by fun_prop
  simp only [← density hv] at h
  rw [h]
  congr 1
  funext y
  rw [Real.exp_sum, ENNReal.ofReal_prod_of_nonneg fun _ _ => (Real.exp_nonneg _)]

lemma tail (hv : v ≠ 0) {m m₀ R : ℝ} (hm : |m| ≤ m₀) (hR : m₀ ≤ R) : gaussianReal m v {y | R < |y|} ≤ ENNReal.ofReal (2 * Real.exp (-(R - m₀) ^ 2 / (2 * v))) := by
  have v0 : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.2 hv
  have hm' := abs_le.1 hm
  have g : ∀ t, mgf id (gaussianReal m v) t = Real.exp (m * t + v * t ^ 2 / 2) := fun t => by
    rw [mgf_gaussianReal (p := gaussianReal m v) (X := id) (μ := m) (v := v) (by simp)]
  have t0 : 0 ≤ (R - m₀) / v := div_nonneg (by linarith) v0.le
  have ex : ∀ a : ℝ, a ≤ m₀ → -((R - m₀) / v) * R + (a * ((R - m₀) / v) + v * ((R - m₀) / v) ^ 2 / 2) ≤ -(R - m₀) ^ 2 / (2 * v) := fun a ha => by
    have e : -((R - m₀) / v) * R + (m₀ * ((R - m₀) / v) + v * ((R - m₀) / v) ^ 2 / 2) = -(R - m₀) ^ 2 / (2 * v) := by field_simp; ring
    rw [← e]; gcongr
  have up : (gaussianReal m v).real {y | R ≤ id y} ≤ Real.exp (-(R - m₀) ^ 2 / (2 * v)) := by
    refine (measure_ge_le_exp_mul_mgf (X := id) R (t := (R - m₀) / v) t0 (integrable_exp_mul_gaussianReal _)).trans ?_
    rw [g, ← Real.exp_add]
    exact Real.exp_le_exp.2 (ex m hm'.2)
  have low : (gaussianReal m v).real {y | id y ≤ -R} ≤ Real.exp (-(R - m₀) ^ 2 / (2 * v)) := by
    refine (measure_le_le_exp_mul_mgf (X := id) (-R) (t := -((R - m₀) / v)) (by linarith) (integrable_exp_mul_gaussianReal _)).trans ?_
    rw [g, ← Real.exp_add]
    refine Real.exp_le_exp.2 (le_trans (le_of_eq ?_) (ex (-m) (by linarith)))
    ring
  have sub : {y : ℝ | R < |y|} ⊆ {y | R ≤ id y} ∪ {y | id y ≤ -R} := fun y hy => by
    rcases lt_abs.1 (show R < |y| from hy) with h | h
    · exact Or.inl h.le
    · exact Or.inr (show y ≤ -R by linarith)
  refine (measure_mono sub).trans ((measure_union_le _ _).trans ?_)
  rw [two_mul, ENNReal.ofReal_add (Real.exp_nonneg _) (Real.exp_nonneg _)]
  exact add_le_add ((ENNReal.le_ofReal_iff_toReal_le (measure_ne_top _ _) (Real.exp_nonneg _)).2 up) ((ENNReal.le_ofReal_iff_toReal_le (measure_ne_top _ _) (Real.exp_nonneg _)).2 low)
end Noise

/-! ## A body in episodes with known moves, and hidden linear pay -/

section Hired
variable {k U O : Type} [Fintype k] [MeasurableSpace U] [Fintype O] [MeasurableSpace O] [MeasurableSingletonClass O] {L : ℕ}
variable (E : PricedEpisodes.Body k U O L) (v : ℝ≥0)

/-- What the acts of an episode pay in the mean, in the world `w`. -/
def means (w : k → ℝ) (u : U) (o : O) (l : Fin L) : ℝ := E.key l u o ⬝ᵥ w

/-- The odds of a course and its pays beside no pay at all, without the chance of the course. -/
noncomputable def expo (w : k → ℝ) (u : U) (o : O) (y : Fin L → ℝ) : ℝ := ∑ l, (means E w u o l * y l - means E w u o l ^ 2 / 2) / v

/-- Any course, and noise alone. -/
noncomputable def base (O : Type) [MeasurableSpace O] (L : ℕ) (v : ℝ≥0) : Measure (O × (Fin L → ℝ)) := Measure.count.prod (Measure.pi fun _ : Fin L => gaussianReal 0 v)

noncomputable def odds (q : (k → ℝ) × U × (O × (Fin L → ℝ))) : ℝ≥0∞ := ENNReal.ofReal (E.p q.2.1 q.2.2.1) * ENNReal.ofReal (Real.exp (expo E v q.1 q.2.1 q.2.2.1 q.2.2.2))

lemma means_meas (l : Fin L) : Measurable fun q : (k → ℝ) × U × O => means E q.1 q.2.1 q.2.2 l := by
  have h : ∀ i, Measurable fun q : U × O => E.key l q.1 q.2 i := fun i => measurable_from_prod_countable_left fun o => (E.mkey l o).eval
  exact Finset.measurable_sum _ fun i _ => ((h i).comp measurable_snd).mul (by fun_prop)

lemma expo_meas : Measurable fun q : (k → ℝ) × U × (O × (Fin L → ℝ)) => expo E v q.1 q.2.1 q.2.2.1 q.2.2.2 := by
  refine Finset.measurable_sum _ fun l _ => ?_
  have h : Measurable fun q : (k → ℝ) × U × (O × (Fin L → ℝ)) => means E q.1 q.2.1 q.2.2.1 l := (means_meas E l).comp (f := fun q : (k → ℝ) × U × (O × (Fin L → ℝ)) => (q.1, q.2.1, q.2.2.1)) (by fun_prop)
  exact ((h.mul (by fun_prop)).sub ((h.pow_const 2).div_const 2)).div_const _

lemma odds_meas : Measurable (odds E v) := by
  have h : Measurable fun q : U × O => E.p q.1 q.2 := measurable_from_prod_countable_left fun o => E.mp o
  exact ((h.comp (f := fun q : (k → ℝ) × U × (O × (Fin L → ℝ)) => (q.2.1, q.2.2.1)) (by fun_prop)).ennreal_ofReal).mul (Real.measurable_exp.comp (expo_meas E v)).ennreal_ofReal

lemma lint_base {F : O × (Fin L → ℝ) → ℝ≥0∞} (hF : Measurable F) : ∫⁻ x, F x ∂base O L v = ∑ o, ∫⁻ y, F (o, y) ∂Measure.pi fun _ : Fin L => gaussianReal 0 v := by
  rw [base, lintegral_prod _ hF.aemeasurable, lintegral_count, tsum_fintype]

instance base_fin : SFinite (base O L v) := by unfold base; infer_instance

/-- The law of what an episode shows: the course, and what each act paid. -/
noncomputable def shown : Kernel ((k → ℝ) × U) (O × (Fin L → ℝ)) := Kernel.withDensity (Kernel.const _ (base O L v)) fun x o => odds E v (x.1, x.2, o)

lemma shown_density (w : k → ℝ) (u : U) : shown E v (w, u) = (base O L v).withDensity fun o => odds E v (w, u, o) := by
  have h : Measurable (Function.uncurry fun (x : (k → ℝ) × U) (o : O × (Fin L → ℝ)) => odds E v (x.1, x.2, o)) := (odds_meas E v).comp (f := fun q : ((k → ℝ) × U) × (O × (Fin L → ℝ)) => (q.1.1, q.1.2, q.2)) (by fun_prop)
  rw [shown, Kernel.withDensity_apply _ h]; rfl

variable {v}
/-- **It is what it should be**: the course `o` with its chance, and each act paid its key times the hidden numbers, and noise of variance `v`. -/
lemma lint_shown (hv : v ≠ 0) (w : k → ℝ) (u : U) {F : O × (Fin L → ℝ) → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ x, F x ∂shown E v (w, u) = ∑ o, ENNReal.ofReal (E.p u o) * ∫⁻ y, F (o, y) ∂Measure.pi fun l => gaussianReal (means E w u o l) v := by
  have m1 : Measurable fun o => odds E v (w, u, o) := (odds_meas E v).comp (by fun_prop)
  rw [shown_density, lintegral_withDensity_eq_lintegral_mul _ m1 hF, lint_base v (m1.mul hF)]
  refine sum_congr rfl fun o _ => ?_
  have m2 : Measurable fun y : Fin L → ℝ => ENNReal.ofReal (Real.exp (expo E v w u o y)) := (Real.measurable_exp.comp ((expo_meas E v).comp (f := fun y : Fin L → ℝ => (w, u, (o, y))) (by fun_prop))).ennreal_ofReal
  have m3 : Measurable fun y : Fin L → ℝ => F (o, y) := hF.comp (by fun_prop)
  have h := lintegral_withDensity_eq_lintegral_mul (Measure.pi fun _ : Fin L => gaussianReal 0 v) m2 m3
  have hd : Measure.pi (fun l => gaussianReal (means E w u o l) v) = (Measure.pi fun _ : Fin L => gaussianReal 0 v).withDensity fun y => ENNReal.ofReal (Real.exp (expo E v w u o y)) := densities hv _
  rw [hd, h, ← lintegral_const_mul _ (m2.mul m3)]
  exact lintegral_congr fun y => by simp only [Pi.mul_apply, odds]; ring

lemma shown_one (hv : v ≠ 0) : IsMarkovKernel (shown E v) := ⟨fun x => ⟨by
  have h := lint_shown E hv x.1 x.2 (F := fun _ => 1) measurable_const
  simp only [lintegral_one, measure_univ, mul_one] at h
  rw [h, ← ENNReal.ofReal_sum_of_nonneg fun o _ => E.nn _ _, E.one, ENNReal.ofReal_one]⟩⟩

/-- Without the chances of the courses, each course has one in all. -/
lemma lint_expo (hv : v ≠ 0) (w : k → ℝ) (u : U) : ∫⁻ x : O × (Fin L → ℝ), ENNReal.ofReal (Real.exp (expo E v w u x.1 x.2)) ∂base O L v = Fintype.card O := by
  have m : Measurable fun x : O × (Fin L → ℝ) => ENNReal.ofReal (Real.exp (expo E v w u x.1 x.2)) := (Real.measurable_exp.comp ((expo_meas E v).comp (f := fun x : O × (Fin L → ℝ) => (w, u, x)) (by fun_prop))).ennreal_ofReal
  rw [lint_base v m]
  refine (sum_congr rfl fun o _ => (?_ : _ = (1 : ℝ≥0∞))).trans (by simp)
  have h := measure_univ (μ := Measure.pi fun l => gaussianReal (means E w u o l) v)
  rw [densities hv, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at h
  exact h

lemma pay_meas : Measurable fun x : (k → ℝ) × U => E.pay x.1 x.2 := by
  classical
  have h := E.keys_meas
  exact (Finset.measurable_sum _ fun i _ => ((h.eval).comp measurable_snd).mul (by fun_prop)).sub (E.mfare.comp measurable_snd)

/-- **The body**: a way through an episode loses what it is paid less than `top`, in the mean, and the episode shows its course and what each act was paid. -/
noncomputable def hired (hv : v ≠ 0) (top : (k → ℝ) → ℝ) (mt : Measurable top) : Body (k → ℝ) U (O × (Fin L → ℝ)) where
  lack x := ENNReal.ofReal (top x.1 - E.pay x.1 x.2)
  meas := ((mt.comp measurable_fst).sub (pay_meas E)).ennreal_ofReal
  see := shown E v
  one := shown_one E hv

/-- An episode with a pay beyond `R`. -/
def wild (O : Type) (L : ℕ) (R : ℝ) : Set (O × (Fin L → ℝ)) := {x | ∃ l, R < |x.2 l|}

lemma wild_meas (R : ℝ) : MeasurableSet (wild O L R) := by
  have : wild O L R = ⋃ l, {x | R < |x.2 l|} := by ext x; simp [wild]
  rw [this]
  exact MeasurableSet.iUnion fun l => measurableSet_lt measurable_const (by fun_prop)

lemma wild_rare (hv : v ≠ 0) {w : k → ℝ} {u : U} {m₀ R : ℝ} (hm : ∀ o l, |means E w u o l| ≤ m₀) (hR : m₀ ≤ R) : shown E v (w, u) (wild O L R) ≤ L * ENNReal.ofReal (2 * Real.exp (-(R - m₀) ^ 2 / (2 * v))) := by
  rw [← lintegral_indicator_one (wild_meas R), lint_shown E hv w u (measurable_const.indicator (wild_meas R) : Measurable ((wild O L R).indicator 1))]
  set β := (L : ℝ≥0∞) * ENNReal.ofReal (2 * Real.exp (-(R - m₀) ^ 2 / (2 * v)))
  calc _ ≤ ∑ o, ENNReal.ofReal (E.p u o) * β := by
        refine sum_le_sum fun o _ => mul_le_mul_right ?_ _
        have m1 : ∀ l : Fin L, MeasurableSet {y : Fin L → ℝ | R < |y l|} := fun l => measurableSet_lt measurable_const (by fun_prop)
        calc _ ≤ ∫⁻ y, ∑ l : Fin L, {y : Fin L → ℝ | R < |y l|}.indicator 1 y ∂Measure.pi fun l => gaussianReal (means E w u o l) v := lintegral_mono fun y => by
              by_cases h : (o, y) ∈ wild O L R
              · obtain ⟨l, hl⟩ := h
                rw [Set.indicator_of_mem (show (o, y) ∈ wild O L R from ⟨l, hl⟩)]
                calc (1 : ℝ≥0∞) = {y : Fin L → ℝ | R < |y l|}.indicator 1 y := (Set.indicator_of_mem (s := {y : Fin L → ℝ | R < |y l|}) hl (1 : (Fin L → ℝ) → ℝ≥0∞)).symm
                  _ ≤ _ := single_le_sum (f := fun l : Fin L => {y : Fin L → ℝ | R < |y l|}.indicator (1 : (Fin L → ℝ) → ℝ≥0∞) y) (fun _ _ => zero_le) (mem_univ l)
              · rw [Set.indicator_of_notMem h]; exact zero_le
          _ = ∑ l : Fin L, gaussianReal (means E w u o l) v {y | R < |y|} := by
              rw [lintegral_finsetSum (f := fun (l : Fin L) (y : Fin L → ℝ) => {y : Fin L → ℝ | R < |y l|}.indicator (1 : (Fin L → ℝ) → ℝ≥0∞) y) _ fun l _ => measurable_const.indicator (m1 l)]
              refine sum_congr rfl fun l _ => ?_
              rw [lintegral_indicator_one (m1 l)]
              exact (measurePreserving_eval (fun l => gaussianReal (means E w u o l) v) l).measure_preimage (s := {y : ℝ | R < |y|}) (measurableSet_lt measurable_const (by fun_prop)).nullMeasurableSet
          _ ≤ ∑ _l : Fin L, ENNReal.ofReal (2 * Real.exp (-(R - m₀) ^ 2 / (2 * v))) := sum_le_sum fun l _ => tail hv (hm o l) hR
          _ = _ := by simp [β]
    _ = β := by rw [← sum_mul, ← ENNReal.ofReal_sum_of_nonneg fun o _ => E.nn _ _, E.one, ENNReal.ofReal_one, one_mul]

/-! ### Worlds cut off, ways thinned out -/

/-- A number brought back to `[-r, r]`. -/
def back (r : ℝ) (w : k → ℝ) : k → ℝ := fun i => max (-r) (min r (w i))

lemma back_meas (r : ℝ) : Measurable (back r : (k → ℝ) → k → ℝ) := by unfold back; fun_prop
lemma back_le {r : ℝ} (r0 : 0 ≤ r) (w : k → ℝ) (i) : |back r w i| ≤ r := abs_le.2 ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩
lemma back_id {r : ℝ} {w : k → ℝ} (h : ∀ i, |w i| ≤ r) : back r w = w := by
  funext i
  have := abs_le.1 (h i)
  rw [back, min_eq_right this.2, max_eq_right this.1]

/-- A body with few ways, `way`, where a world is taken for the one that `f` gives. -/
noncomputable def thin {W U D O : Type*} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace D] [MeasurableSpace O] (B : Body W U O) {f : W → W} (mf : Measurable f) {way : D → U} (mw : Measurable way) : Body W D O where
  lack x := B.lack (f x.1, way x.2)
  meas := B.meas.comp ((mf.comp measurable_fst).prodMk (mw.comp measurable_snd))
  see := B.see.comap (fun x : W × D => (f x.1, way x.2)) ((mf.comp measurable_fst).prodMk (mw.comp measurable_snd))
  one := inferInstance

/-- What the state holds: a sum for each hidden number, and one for each two of them; each on a grid. -/
abbrev Sums (k : Type) (Z : ℕ) := k ⊕ k × k → Grid Z

/-- The hidden numbers and their products, at most one. -/
noncomputable def told_of (r : ℝ) : k ⊕ k × k → (k → ℝ) → ℝ := Sum.elim (fun i w => back r w i / r) fun j w => back r w j.1 * back r w j.2 / r ^ 2
/-- What an episode adds: the pays times the keys, and the products of the keys. -/
noncomputable def adds (v : ℝ≥0) (r : ℝ) : k ⊕ k × k → U → O × (Fin L → ℝ) → ℝ :=
  Sum.elim (fun i u x => r / v * ∑ l : Fin L, E.key l u x.1 i * x.2 l) fun j u x => -(r ^ 2 / (2 * v)) * ∑ l : Fin L, E.key l u x.1 j.1 * E.key l u x.1 j.2

lemma told_meas (r : ℝ) (i : k ⊕ k × k) : Measurable (told_of r i) := by
  have := fun i => (back_meas (k := k) r).eval (a := i)
  rcases i with i | j
  · exact (this i).div_const _
  · exact ((this j.1).mul (this j.2)).div_const _

lemma told_le {r : ℝ} (r0 : 0 < r) (i : k ⊕ k × k) (w : k → ℝ) : |told_of r i w| ≤ 1 := by
  have b := back_le (k := k) r0.le
  rcases i with i | j
  · simp only [told_of, Sum.elim_inl]
    rw [abs_div, abs_of_pos r0, div_le_one r0]; exact b w i
  · simp only [told_of, Sum.elim_inr]
    rw [abs_div, abs_of_pos (by positivity : 0 < r ^ 2), div_le_one (by positivity), abs_mul, sq]
    exact mul_le_mul (b w _) (b w _) (abs_nonneg _) r0.le

lemma adds_meas (v : ℝ≥0) (r : ℝ) (i : k ⊕ k × k) (u : U) : Measurable (adds E v r i u) := by
  have key : ∀ (l : Fin L) i, Measurable fun x : O × (Fin L → ℝ) => E.key l u x.1 i := fun l i => (measurable_of_countable fun o => E.key l u o i).comp measurable_fst
  rcases i with i | j
  · exact (Finset.measurable_sum _ fun l _ => (key l i).mul (by fun_prop)).const_mul _
  · exact (Finset.measurable_sum _ fun l _ => (key l _).mul (key l _)).const_mul _

/-- **The odds are made of `k + k²` sums, however many ways there are.** -/
lemma expo_sums {r : ℝ} (hr : 0 < r) (w : k → ℝ) (u : U) (x : O × (Fin L → ℝ)) : expo E v (back r w) u x.1 x.2 = ∑ i, told_of r i w * adds E v r i u x := by
  have r0 := hr.ne'
  have e1 : ∑ i, back r w i / r * (r / v * ∑ l : Fin L, E.key l u x.1 i * x.2 l) = ∑ l : Fin L, means E (back r w) u x.1 l * x.2 l / v := by
    simp only [means, dotProduct, mul_sum, sum_mul, sum_div]
    rw [sum_comm]
    exact sum_congr rfl fun l _ => sum_congr rfl fun i _ => by field_simp
  have e2 : ∑ j : k × k, back r w j.1 * back r w j.2 / r ^ 2 * (-(r ^ 2 / (2 * v)) * ∑ l : Fin L, E.key l u x.1 j.1 * E.key l u x.1 j.2) = -∑ l : Fin L, means E (back r w) u x.1 l ^ 2 / 2 / v := by
    have e : ∀ l : Fin L, means E (back r w) u x.1 l ^ 2 = ∑ j : k × k, (E.key l u x.1 j.1 * back r w j.1) * (E.key l u x.1 j.2 * back r w j.2) := fun l => by
      rw [sq, means, dotProduct, Finset.sum_mul_sum, Fintype.sum_prod_type]
    simp only [e, mul_sum, sum_div, ← sum_neg_distrib]
    rw [sum_comm]
    exact sum_congr rfl fun l _ => sum_congr rfl fun j _ => by field_simp
  rw [Fintype.sum_sum_type]
  simp only [told_of, adds, Sum.elim_inl, Sum.elim_inr]
  rw [e1, e2, expo, ← sub_eq_add_neg, ← sum_sub_distrib]
  exact sum_congr rfl fun l _ => by ring

lemma means_le {K r : ℝ} (hK : ∀ (l : Fin L) u o i, |E.key l u o i| ≤ K) {w : k → ℝ} (hw : ∀ i, |w i| ≤ r) (u : U) (o : O) (l : Fin L) : |means E w u o l| ≤ Fintype.card k * (K * r) := by
  rw [means, dotProduct]
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ (K * r) fun i _ => ?_).trans (by rw [nsmul_eq_mul]; rfl))
  rw [abs_mul]; exact mul_le_mul (hK l u o i) (hw i) (abs_nonneg _) ((abs_nonneg _).trans (hK l u o i))

/-- How much an episode adds to a sum at most, if no pay is beyond `R`. -/
noncomputable def most_adds (L : ℕ) (v : ℝ≥0) (K r R : ℝ) : ℝ := r / v * (L * (K * R)) + r ^ 2 / (2 * v) * (L * (K * K))

lemma adds_le (v : ℝ≥0) {K r R : ℝ} (r0 : 0 ≤ r) (R0 : 0 ≤ R) (K0 : 0 ≤ K) (hK : ∀ (l : Fin L) u o i, |E.key l u o i| ≤ K) (i) (u : U) {x : O × (Fin L → ℝ)} (hx : x ∉ wild O L R) : |adds E v r i u x| ≤ most_adds L v K r R := by
  have hy : ∀ l, |x.2 l| ≤ R := fun l => not_lt.1 fun h => hx ⟨l, h⟩
  have a1 : 0 ≤ r / v * (L * (K * R)) := by positivity
  have a2 : 0 ≤ r ^ 2 / (2 * v) * (L * (K * K)) := by positivity
  rcases i with i | j
  · refine le_trans ?_ (le_add_of_nonneg_right a2)
    simp only [adds, Sum.elim_inl]
    rw [abs_mul, abs_of_nonneg (by positivity)]
    gcongr
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ (K * R) fun l _ => ?_).trans (by simp))
    rw [abs_mul]; exact mul_le_mul (hK l u _ i) (hy l) (abs_nonneg _) K0
  · refine le_trans ?_ (le_add_of_nonneg_left a1)
    simp only [adds, Sum.elim_inr]
    rw [abs_mul, abs_neg, abs_of_nonneg (by positivity)]
    gcongr
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ (K * K) fun l _ => ?_).trans (by simp))
    rw [abs_mul]; exact mul_le_mul (hK l u _ _) (hK l u _ _) (abs_nonneg _) K0

section Cut
variable [TopologicalSpace U] [CompactSpace U] [Nonempty U] [OpensMeasurableSpace U]
variable {top : (k → ℝ) → ℝ} {mt : Measurable top}

/-- **Few ways do for all**, in all worlds that aren't cut off: what is lost is off by no more than one likes, and so are the chances of all that is shown, but for wild pays. -/
lemma thinned (hv : v ≠ 0) (hp : ∀ o, Continuous fun u => E.p u o) (hk : ∀ l o, Continuous fun u => E.key l u o) (hf : Continuous E.fare) {r R κ τ : ℝ} (R0 : 0 ≤ R) (κ0 : 0 < κ) (τ0 : 0 < τ) {β : ℝ≥0∞} (hβ : ∀ w u, shown E v (back r w, u) (wild O L R) ≤ β) :
    ∃ (n : ℕ) (way : Fin (n + 1) → U) (near : U → Fin (n + 1)), Measurable near ∧ ∀ w : k → ℝ, (∀ i, |w i| ≤ r) → ∀ u,
      ENNReal.ofReal (top w - E.pay w (way (near u))) ≤ ENNReal.ofReal (top w - E.pay w u) + ENNReal.ofReal τ ∧
      ∀ F : O × (Fin L → ℝ) → ℝ≥0∞, Measurable F → ∀ K, (∀ o, F o ≤ K) → ∫⁻ o, F o ∂shown E v (w, way (near u)) ≤ ENNReal.ofReal (Real.exp κ) * ∫⁻ o, F o ∂shown E v (w, u) + K * (β + ENNReal.ofReal τ) := by
  classical
  set c : ℝ := Fintype.card O + 1 with hc
  have c0 : 0 < c := by positivity
  let f : (O ⊕ O) ⊕ Unit → U × ((k → ℝ) × (Fin L → ℝ)) → ℝ := Sum.elim (Sum.elim (fun o q => expo E v q.2.1 q.1 o q.2.2) fun o q => E.p q.1 o) fun _ q => E.pay q.2.1 q.1
  have ck : ∀ (l : Fin L) o, Continuous fun q : U × ((k → ℝ) × (Fin L → ℝ)) => means E q.2.1 q.1 o l := fun l o => by
    unfold means
    exact Continuous.dotProduct ((hk l o).comp continuous_fst) (by fun_prop)
  have cf : ∀ j, Continuous (f j) := by
    rintro ((o | o) | _)
    · change Continuous fun q : U × ((k → ℝ) × (Fin L → ℝ)) => ∑ l, (means E q.2.1 q.1 o l * q.2.2 l - means E q.2.1 q.1 o l ^ 2 / 2) / v
      refine continuous_finsetSum _ fun l _ => ?_
      have := ck l o
      fun_prop
    · exact (hp o).comp continuous_fst
    · change Continuous fun q : U × ((k → ℝ) × (Fin L → ℝ)) => E.keys q.1 ⬝ᵥ q.2.1 - E.fare q.1
      have h : Continuous E.keys := by
        unfold PricedEpisodes.Body.keys
        refine continuous_finsetSum _ fun o _ => Continuous.smul (hp o) ?_
        exact continuous_finsetSum (s := range L) (f := fun l u => E.key l u o) fun l _ => hk l o
      exact (Continuous.dotProduct (h.comp continuous_fst) (by fun_prop)).sub (hf.comp continuous_fst)
  let Z : Set ((k → ℝ) × (Fin L → ℝ)) := (Set.univ.pi fun _ => Set.Icc (-r) r) ×ˢ Set.univ.pi fun _ => Set.Icc (-R) R
  have hZ : IsCompact Z := (isCompact_univ_pi fun _ => isCompact_Icc).prod (isCompact_univ_pi fun _ => isCompact_Icc)
  obtain ⟨n, way, near, mn, h⟩ := net cf hZ (τ := min κ (τ / c)) (by positivity)
  refine ⟨n, way, near, mn, fun w hw u => ?_⟩
  have z0 : (w, (0 : Fin L → ℝ)) ∈ Z := ⟨fun i _ => abs_le.1 (hw i), fun l _ => by simpa using R0⟩
  have tc : τ / c ≤ τ := div_le_self τ0.le (by rw [hc]; linarith [(Nat.cast_nonneg (Fintype.card O) : (0 : ℝ) ≤ _)])
  constructor
  · have h1 := (abs_lt.1 (h (Sum.inr ()) u _ z0)).1
    have h2 : (E.pay w (way (near u)) : ℝ) - E.pay w u = f (Sum.inr ()) (way (near u), w, 0) - f (Sum.inr ()) (u, w, 0) := rfl
    have h3 := min_le_right κ (τ / c)
    exact (ENNReal.ofReal_le_ofReal (by linarith)).trans ENNReal.ofReal_add_le
  · intro F hF K hK
    have wb : back r w = w := back_id hw
    have b1 := hβ w (way (near u)); rw [wb] at b1
    have hE : ∀ x : O × (Fin L → ℝ), x ∉ wild O L R → expo E v w (way (near u)) x.1 x.2 ≤ expo E v w u x.1 x.2 + κ := fun x hx => by
      have hy : ∀ l, |x.2 l| ≤ R := fun l => not_lt.1 fun h => hx ⟨l, h⟩
      have h1 := (abs_lt.1 (h (Sum.inl (Sum.inl x.1)) u (w, x.2) ⟨fun i _ => abs_le.1 (hw i), fun l _ => abs_le.1 (hy l)⟩)).2
      have h2 := min_le_left κ (τ / c)
      have h3 : expo E v w (way (near u)) x.1 x.2 - expo E v w u x.1 x.2 < min κ (τ / c) := h1
      linarith
    have hP : ∀ o, E.p (way (near u)) o ≤ E.p u o + τ / c := fun o => by
      have h1 : E.p (way (near u)) o - E.p u o < min κ (τ / c) := (abs_lt.1 (h (Sum.inl (Sum.inr o)) u _ z0)).2
      have h2 := min_le_right κ (τ / c)
      linarith
    generalize way (near u) = u' at *
    have mo : ∀ u, Measurable fun x : O × (Fin L → ℝ) => odds E v (w, u, x) := fun u => (odds_meas E v).comp (by fun_prop)
    have mX : Measurable fun x : O × (Fin L → ℝ) => ENNReal.ofReal (Real.exp (expo E v w u' x.1 x.2)) := (Real.measurable_exp.comp ((expo_meas E v).comp (f := fun x : O × (Fin L → ℝ) => (w, u', x)) (by fun_prop))).ennreal_ofReal
    have each : ∀ x, odds E v (w, u', x) * F x ≤ ENNReal.ofReal (Real.exp κ) * (odds E v (w, u, x) * F x) + (K * ENNReal.ofReal (τ / c) * ENNReal.ofReal (Real.exp (expo E v w u' x.1 x.2)) + K * (wild O L R).indicator (fun x => odds E v (w, u', x)) x) := fun x => by
      by_cases hx : x ∈ wild O L R
      · rw [Set.indicator_of_mem hx, mul_comm]
        exact (mul_le_mul_left (hK x) _).trans (le_add_self.trans le_add_self)
      · rw [Set.indicator_of_notMem hx, mul_zero, add_zero]
        simp only [odds]
        calc _ ≤ (ENNReal.ofReal (E.p u x.1) + ENNReal.ofReal (τ / c)) * ENNReal.ofReal (Real.exp (expo E v w u' x.1 x.2)) * F x := by
              gcongr; exact (ENNReal.ofReal_le_ofReal (hP _)).trans ENNReal.ofReal_add_le
          _ = ENNReal.ofReal (E.p u x.1) * ENNReal.ofReal (Real.exp (expo E v w u' x.1 x.2)) * F x + F x * ENNReal.ofReal (τ / c) * ENNReal.ofReal (Real.exp (expo E v w u' x.1 x.2)) := by ring
          _ ≤ ENNReal.ofReal (E.p u x.1) * (ENNReal.ofReal (Real.exp κ) * ENNReal.ofReal (Real.exp (expo E v w u x.1 x.2))) * F x + K * ENNReal.ofReal (τ / c) * ENNReal.ofReal (Real.exp (expo E v w u' x.1 x.2)) := by
              gcongr
              · rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add]
                exact ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (by linarith [hE x hx]))
              · exact hK x
          _ = _ := by ring
    have i1 : ∀ u, ∫⁻ o, F o ∂shown E v (w, u) = ∫⁻ x, odds E v (w, u, x) * F x ∂base O L v := fun u => by
      rw [shown_density]; exact lintegral_withDensity_eq_lintegral_mul _ (mo u) hF
    have i2 : ∫⁻ x, (wild O L R).indicator (fun x => odds E v (w, u', x)) x ∂base O L v ≤ β := by
      rw [lintegral_indicator (wild_meas R), ← withDensity_apply _ (wild_meas R), ← shown_density]; exact b1
    have i3 : ENNReal.ofReal (τ / c) * Fintype.card O ≤ ENNReal.ofReal τ := by
      rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      rw [div_mul_eq_mul_div, div_le_iff₀ c0]
      exact mul_le_mul_of_nonneg_left (by rw [hc]; linarith) τ0.le
    have mF : ∀ u, Measurable fun x : O × (Fin L → ℝ) => odds E v (w, u, x) * F x := fun u => (mo u).mul hF
    rw [i1 u', i1 u]
    refine (lintegral_mono each).trans ?_
    rw [lintegral_add_left ((mF u).const_mul _), lintegral_const_mul _ (mF u), lintegral_add_left (mX.const_mul _), lintegral_const_mul _ mX, lintegral_const_mul _ ((mo u').indicator (wild_meas R)), lint_expo E hv]
    refine add_le_add le_rfl ?_
    calc _ = K * (ENNReal.ofReal (τ / c) * Fintype.card O) + K * ∫⁻ x, (wild O L R).indicator (fun x => odds E v (w, u', x)) x ∂base O L v := by ring
      _ ≤ K * ENNReal.ofReal τ + K * β := by gcongr
      _ = _ := by ring

/-- The worlds that aren't cut off. -/
def kept_worlds (k : Type) (r : ℝ) : Set (k → ℝ) := {w | ∀ i, |w i| ≤ r}
lemma kept_meas (r : ℝ) : MeasurableSet (kept_worlds k r) := by
  have : kept_worlds k r = ⋂ i, {w | |w i| ≤ r} := by ext w; simp [kept_worlds]
  rw [this]; exact MeasurableSet.iInter fun i => measurableSet_le (by fun_prop) measurable_const

variable [DecidableEq k]

/-- **`k + k²` sums on a grid, whatever the ways**, all there is to pay written out. `r`: where the worlds are cut, `R`: the pays; `δ`: how fine the grid is; `τ`: how near the few ways are to all of them, as small as one likes. -/
theorem sums_do (hv : v ≠ 0) (hp : ∀ o, Continuous fun u => E.p u o) (hk : ∀ l o, Continuous fun u => E.key l u o) (hf : Continuous E.fare)
    {K : ℝ} (K0 : 0 ≤ K) (hK : ∀ (l : Fin L) u o i, |E.key l u o i| ≤ K) {A : ℝ} (A0 : 0 ≤ A) (hA : ∀ w u, top w - E.pay w u ≤ A * (1 + ∑ i, |w i|))
    {π : Measure (k → ℝ)} [IsProbabilityMeasure π] {N : ℕ} (hN : 0 < N) {r R δ τ : ℝ} (r0 : 0 < r) (hR : Fintype.card k * (K * r) ≤ R) (δ0 : 0 < δ) (τ0 : 0 < τ) {q : ℕ} (hq : most_adds L v K r R / δ + 1 ≤ q)
    {β M : ℝ≥0∞} (hβ : (L : ℝ≥0∞) * ENNReal.ofReal (2 * Real.exp (-(R - Fintype.card k * (K * r)) ^ 2 / (2 * v))) ≤ β) (hM : ENNReal.ofReal (A * (1 + Fintype.card k * r)) ≤ M) :
    ∃ act wr, loses (hired E hv top mt) (blank π (zero (N * q) : Sums k (N * q))) act wr N ≤
      ENNReal.ofReal (Real.exp (N * (Fintype.card (k ⊕ k × k) * δ))) * (ENNReal.ofReal (Real.exp 1) * full (hired E hv top mt) N (blank π (zero (N * q) : Sums k (N * q)))
        + N * (M * (ENNReal.ofReal (Real.exp 1) * (N * (β + ENNReal.ofReal τ))) + ENNReal.ofReal τ + M * π (kept_worlds k r)ᶜ) + N * N * (β * M))
      + N * ∫⁻ w in (kept_worlds k r)ᶜ, ENNReal.ofReal (A * (1 + ∑ i, |w i|)) ∂π := by
  have m0 : 0 ≤ Fintype.card k * (K * r) := by positivity
  have R0 : 0 ≤ R := m0.trans hR
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have rare : ∀ w u, shown E v (back r w, u) (wild O L R) ≤ β := fun w u => (wild_rare E hv (fun o l => means_le E hK (back_le r0.le w) u o l) hR).trans hβ
  obtain ⟨n, way, near, mn, h⟩ := thinned E (top := top) hv hp hk hf R0 (κ := 1 / N) (by positivity) τ0 rare
  have mw : Measurable way := measurable_of_countable _
  set B := hired E hv top mt with hB
  set B' := thin B (back_meas r) mw with hB'
  have small : ∀ w : k → ℝ, (∀ i, |w i| ≤ r) → ∀ u, B.lack (w, u) ≤ M := fun w hw u => by
    refine (ENNReal.ofReal_le_ofReal ((hA w u).trans ?_)).trans hM
    gcongr
    exact (sum_le_card_nsmul _ _ r fun i _ => hw i).trans (by rw [nsmul_eq_mul]; rfl)
  have hM' : ∀ x, B'.lack x ≤ M := fun x => small _ (back_le r0.le x.1) _
  obtain ⟨act, wr, h1⟩ := numbers_own (B := B') (π := π) (ρ := base O L v) (lik := fun x : (k → ℝ) × Fin (n + 1) × (O × (Fin L → ℝ)) => odds E v (back r x.1, way x.2.1, x.2.2))
    ((odds_meas E v).comp (f := fun x : (k → ℝ) × Fin (n + 1) × (O × (Fin L → ℝ)) => (back r x.1, way x.2.1, x.2.2)) ((by have := back_meas (k := k) r; fun_prop))) (fun w d => shown_density E v _ _) N
    (φ := told_of r) (told_meas r) (told_le r0) (T := fun i d x => adds E v r i (way d) x) (fun i d => adds_meas E v r i _)
    (g := fun d x => ENNReal.ofReal (E.p (way d) x.1)) (fun _ _ => ENNReal.ofReal_ne_top) (fun w d x => by simp only [odds]; rw [expo_sums E r0])
    (fun _ => wild O L R) (fun _ => wild_meas R) (fun w d => rare w (way d)) hM' δ0 (fun i d x hx => adds_le E v r0.le R0 K0 hK i (way d) hx) hq
  refine ⟨through mw act, wr, ?_⟩
  have ip : IsProbabilityMeasure (blank π (zero (N * q) : Sums k (N * q))) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  set s₀ := (zero (N * q) : Sums k (N * q))
  have cut : (blank π s₀) (Prod.fst ⁻¹' (kept_worlds k r)ᶜ) = π (kept_worlds k r)ᶜ := by
    rw [blank, Measure.map_apply (by fun_prop) (measurable_fst (kept_meas r).compl)]; rfl
  have h2 := near_full (B := B) (B' := B') (A := kept_worlds k r) (c₁ := ENNReal.ofReal (Real.exp (1 / N))) (d₁ := β + ENNReal.ofReal τ) (ε := ENNReal.ofReal τ) (M := M) (t := π (kept_worlds k r)ᶜ) mn
    (fun w hw u => by change B.lack (back r w, _) ≤ _; rw [back_id hw]; exact (h w hw u).1)
    (fun w hw u F hF K hK => by change ∫⁻ o, F o ∂B.see (back r w, _) ≤ _; rw [back_id hw]; exact (h w hw u).2 F hF K hK)
    (kept_meas r) (by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.one_le_exp (by positivity))) ENNReal.ofReal_ne_top hM' (fun w hw u => small w hw u) N (c := 1) (d := 0) le_rfl ENNReal.one_ne_top (blank π s₀) (blank π s₀)
    (fun F _ K _ _ => by rw [one_mul, mul_zero, add_zero]) cut.le
  have e1 : ENNReal.ofReal (Real.exp (1 / N)) ^ N = ENNReal.ofReal (Real.exp 1) := by
    rw [← ENNReal.ofReal_pow (Real.exp_nonneg _), ← Real.exp_natCast_mul]; congr 2; field_simp
  rw [e1, one_mul, zero_add] at h2
  have h3 := loses_through (B := B) (B' := B') (A := kept_worlds k r) mw (kept_meas r) (fun w hw x => by change _ = B.lack (back r w, _); rw [back_id hw]) (fun w hw x => by change _ = B.see (back r w, _); rw [back_id hw])
    (Λ := fun w => ENNReal.ofReal (A * (1 + ∑ i, |w i|))) (fun w u => ENNReal.ofReal_le_ofReal (hA w u)) (π := π) s₀ act wr N
  refine h3.trans (add_le_add (h1.trans ?_) le_rfl)
  gcongr

/-- What is lost in the worlds that are cut off, for a belief whose tails are like a normal's. -/
lemma cut_off {π : Measure (k → ℝ)} {a : ℝ} (a0 : 0 < a) (hπ : Integrable (fun w => Real.exp (a * ‖w‖ ^ 2)) π) (A : ℝ) (A0 : 0 ≤ A) :
    ∃ G : ℝ≥0, ∀ r y : ℝ, 0 ≤ r → Real.exp (-(a * r ^ 2 / 2)) ≤ y → π (kept_worlds k r)ᶜ ≤ G * ENNReal.ofReal y ∧ ∫⁻ w in (kept_worlds k r)ᶜ, ENNReal.ofReal (A * (1 + ∑ i, |w i|)) ∂π ≤ G * ENNReal.ofReal y := by
  set c : ℝ := ((Fintype.card k : ℕ) : ℝ) with hc
  have c0 : 0 ≤ c := Nat.cast_nonneg _
  set C₁ : ℝ := (1 + A) * (1 + c + c * (2 / a)) with hC
  have hC1 : 0 ≤ C₁ := by positivity
  set I : ℝ≥0∞ := ∫⁻ w, ENNReal.ofReal (Real.exp (a * ‖w‖ ^ 2)) ∂π with hI
  have It : I ≠ ⊤ := by
    have := hπ.hasFiniteIntegral
    rw [hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall fun _ => (Real.exp_nonneg _))] at this
    exact this.ne
  have Gt : ENNReal.ofReal C₁ * I ≠ ⊤ := ENNReal.mul_ne_top ENNReal.ofReal_ne_top It
  refine ⟨(ENNReal.ofReal C₁ * I).toNNReal, fun r y r0 hy => ?_⟩
  rw [ENNReal.coe_toNNReal Gt]
  have y0 : 0 ≤ y := (Real.exp_nonneg _).trans hy
  have far : ∀ w ∈ (kept_worlds k r)ᶜ, (1 + A) * (1 + ∑ i, |w i|) ≤ C₁ * y * Real.exp (a * ‖w‖ ^ 2) := fun w hw => by
    have h1 : r < ‖w‖ := by
      by_contra h
      exact hw fun i => (norm_le_pi_norm w i).trans (not_lt.1 h)
    have h2 : ∑ i, |w i| ≤ c * ‖w‖ := (sum_le_card_nsmul _ _ ‖w‖ fun i _ => norm_le_pi_norm w i).trans (by rw [nsmul_eq_mul]; rfl)
    set x := ‖w‖
    set b := Real.exp (a * x ^ 2 / 2) with hb
    have b1 : 1 ≤ b := Real.one_le_exp (by positivity)
    have h3 : a * x ^ 2 / 2 ≤ b := by linarith [Real.add_one_le_exp (a * x ^ 2 / 2)]
    have h4 : x ^ 2 ≤ 2 / a * b := by rw [div_mul_eq_mul_div, le_div_iff₀ a0]; linarith
    have h5 : x ≤ 1 + x ^ 2 := by nlinarith [sq_nonneg (x - 1)]
    have h6 : 1 + ∑ i, |w i| ≤ (1 + c + c * (2 / a)) * b := by
      have h7 : c * x ≤ c * (b + 2 / a * b) := mul_le_mul_of_nonneg_left (by linarith) c0
      nlinarith
    have h8 : 1 ≤ y * b := by
      have : Real.exp (-(a * x ^ 2 / 2)) ≤ y := (Real.exp_le_exp.2 (by gcongr)).trans hy
      calc (1 : ℝ) = Real.exp (-(a * x ^ 2 / 2)) * b := by rw [hb, ← Real.exp_add]; simp
        _ ≤ _ := by gcongr
    have h9 : Real.exp (a * x ^ 2) = b * b := by rw [hb, ← Real.exp_add]; congr 1; ring
    rw [h9]
    calc _ ≤ (1 + A) * ((1 + c + c * (2 / a)) * b) := by gcongr
      _ = C₁ * b * 1 := by rw [hC]; ring
      _ ≤ C₁ * b * (y * b) := by gcongr
      _ = _ := by ring
  have all : ∫⁻ w in (kept_worlds k r)ᶜ, ENNReal.ofReal ((1 + A) * (1 + ∑ i, |w i|)) ∂π ≤ ENNReal.ofReal C₁ * I * ENNReal.ofReal y := by
    calc _ ≤ ∫⁻ w in (kept_worlds k r)ᶜ, ENNReal.ofReal (C₁ * y) * ENNReal.ofReal (Real.exp (a * ‖w‖ ^ 2)) ∂π := setLIntegral_mono' (kept_meas r).compl fun w hw => by
          rw [← ENNReal.ofReal_mul (by positivity)]; exact ENNReal.ofReal_le_ofReal (far w hw)
      _ ≤ ENNReal.ofReal (C₁ * y) * I := (setLIntegral_le_lintegral _ _).trans (lintegral_const_mul' _ _ ENNReal.ofReal_ne_top).le
      _ = _ := by rw [ENNReal.ofReal_mul hC1]; ring
  have s0 : ∀ w : k → ℝ, 0 ≤ ∑ i, |w i| := fun w => sum_nonneg fun _ _ => abs_nonneg _
  constructor
  · refine le_trans ?_ all
    rw [← setLIntegral_one]
    refine lintegral_mono fun w => ?_
    rw [← ENNReal.ofReal_one]
    exact ENNReal.ofReal_le_ofReal (by nlinarith [s0 w, mul_nonneg A0 (s0 w)])
  · exact (lintegral_mono fun w => ENNReal.ofReal_le_ofReal (by nlinarith [s0 w])).trans all

/-- **The state needn't grow with the ways.** Any compact set of ways, chances, keys and fares continuous, normal noise, a belief with tails like a normal's: `k + k²` whole numbers of size `C N² (1 + log N)` stand within `e²` of the best agent with the whole record, and a rest `C / N`. `C` is of the body and the belief, not of `N`. -/
theorem any_ways_enough (hv : v ≠ 0) (hp : ∀ o, Continuous fun u => E.p u o) (hk : ∀ l o, Continuous fun u => E.key l u o) (hf : Continuous E.fare)
    {A : ℝ} (A0 : 0 ≤ A) (hA : ∀ w u, top w - E.pay w u ≤ A * (1 + ∑ i, |w i|))
    {π : Measure (k → ℝ)} [IsProbabilityMeasure π] {a : ℝ} (a0 : 0 < a) (hπ : Integrable (fun w => Real.exp (a * ‖w‖ ^ 2)) π) :
    ∃ C : ℝ≥0, ∀ N : ℕ, 0 < N → ∃ Z : ℕ, (Z : ℝ) ≤ C * N ^ 2 * (1 + Real.log N) ∧
      ∃ act wr, loses (hired E hv top mt) (blank π (zero Z : Sums k Z)) act wr N ≤ ENNReal.ofReal (Real.exp 2) * full (hired E hv top mt) N (blank π (zero Z : Sums k Z)) + C / N := by
  obtain ⟨K, K0, hK⟩ : ∃ K : ℝ, 0 ≤ K ∧ ∀ (l : Fin L) u o i, |E.key l u o i| ≤ K := by
    have h : ∀ j : Fin L × O, ∃ b, ∀ u, ‖E.key j.1 u j.2‖ ≤ b := fun j => by
      obtain ⟨b, hb⟩ := (isCompact_range (hk j.1 j.2).norm).bddAbove
      exact ⟨b, fun u => hb ⟨u, rfl⟩⟩
    choose b hb using h
    refine ⟨∑ j, |b j|, sum_nonneg fun _ _ => abs_nonneg _, fun l u o i => ?_⟩
    exact (norm_le_pi_norm (E.key l u o) i).trans ((hb (l, o) u).trans ((le_abs_self _).trans (single_le_sum (f := fun j => |b j|) (fun _ _ => abs_nonneg _) (mem_univ (l, o)))))
  obtain ⟨G, hG⟩ := cut_off (k := k) a0 hπ A A0
  have v0 : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.2 hv
  set c : ℝ := ((Fintype.card k : ℕ) : ℝ) with hc
  have c0 : 0 ≤ c := Nat.cast_nonneg _
  set p : ℝ := ((Fintype.card (k ⊕ k × k) : ℕ) : ℝ) with hp'
  have p0 : 0 ≤ p := Nat.cast_nonneg _
  set r₀ : ℝ := √(8 / a) with hr0
  have r00 : 0 < r₀ := Real.sqrt_pos.2 (by positivity)
  have r2 : a * r₀ ^ 2 = 8 := by rw [hr0, Real.sq_sqrt (by positivity)]; field_simp
  set ω : ℝ := √(8 * v) with hω
  have ω2 : ω ^ 2 = 8 * v := Real.sq_sqrt (by positivity)
  set R₀ : ℝ := c * (K * r₀) + ω with hR0
  have R00 : 0 ≤ R₀ := by positivity
  set Q₀ : ℝ := r₀ / v * (L * (K * R₀)) + r₀ ^ 2 / (2 * v) * (L * (K * K)) with hQ0
  have Q00 : 0 ≤ Q₀ := by positivity
  set M₀ : ℝ≥0∞ := ENNReal.ofReal (A * (1 + c * r₀)) with hM0
  set e : ℝ≥0∞ := ENNReal.ofReal (Real.exp 1) with he
  set D : ℝ≥0∞ := e * (M₀ * e * (2 * L + 1) + 1 + M₀ * G + 2 * L * M₀) + G with hD
  have Dt : D ≠ ⊤ := by rw [hD, he, hM0]; finiteness
  refine ⟨D.toNNReal + (Q₀ * (p + 1) + 2).toNNReal, fun N hN => ?_⟩
  have N1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have N0 : (0 : ℝ) < N := by linarith
  set lam : ℝ := 1 + Real.log N with hlam
  have l1 : 1 ≤ lam := by have := Real.log_nonneg N1; linarith
  have lN : lam ≤ N := by have := Real.log_le_sub_one_of_pos N0; linarith
  set s : ℝ := √lam with hs
  have s2 : s ^ 2 = lam := Real.sq_sqrt (by linarith)
  have s1 : 1 ≤ s := by rw [hs, Real.one_le_sqrt]; exact l1
  have sN : s ≤ N := by nlinarith
  have small : Real.exp (-(4 * lam)) ≤ (1 / N) ^ 4 := by
    have h1 : (1 / N : ℝ) ^ 4 = Real.exp (-(4 * Real.log N)) := by
      rw [Real.exp_neg, show (4 : ℝ) * Real.log N = (4 : ℕ) * Real.log N by norm_num, Real.exp_natCast_mul, Real.exp_log N0]; simp
    rw [h1]; exact Real.exp_le_exp.2 (by linarith)
  set x : ℝ≥0∞ := (N : ℝ≥0∞)⁻¹ with hx
  have Nx : (N : ℝ≥0∞) * x = 1 := ENNReal.mul_inv_cancel (by exact_mod_cast hN.ne') (ENNReal.natCast_ne_top N)
  have x4 : ENNReal.ofReal ((1 / N) ^ 4) = x ^ 4 := by
    rw [ENNReal.ofReal_pow (by positivity), one_div, ENNReal.ofReal_inv_of_pos N0, ENNReal.ofReal_natCast]
  have x1 : x ≤ 1 := by rw [hx, ENNReal.inv_le_one]; exact_mod_cast hN
  obtain ⟨t1, t2⟩ := hG (r₀ * s) ((1 / N) ^ 4) (by positivity) (le_trans (le_of_eq (by
    congr 2
    calc a * (r₀ * s) ^ 2 / 2 = a * r₀ ^ 2 * s ^ 2 / 2 := by ring
      _ = _ := by rw [r2, s2]; ring)) small)
  rw [x4] at t1 t2
  set q : ℕ := ⌈Q₀ * lam * ((p + 1) * N)⌉₊ + 1 with hq
  have p1 : 0 < p + 1 := by linarith
  have madd : most_adds L v K (r₀ * s) (R₀ * s) = Q₀ * lam := by rw [most_adds, hQ0, ← s2]; ring
  obtain ⟨act, wr, h⟩ := sums_do E (mt := mt) hv hp hk hf K0 hK A0 hA (π := π) hN (r := r₀ * s) (R := R₀ * s) (δ := 1 / ((p + 1) * N)) (τ := (1 / N) ^ 4) (by positivity)
    (by rw [hR0]; nlinarith [mul_nonneg (Real.sqrt_nonneg (8 * v)) (by linarith : 0 ≤ s)]) (by positivity) (by positivity) (q := q)
    (by rw [madd, div_div_eq_mul_div, div_one, hq]; push_cast; linarith [Nat.le_ceil (Q₀ * lam * ((p + 1) * N))])
    (β := 2 * L * x ^ 4) (M := M₀ * N) (by
      have e1 : -(R₀ * s - c * (K * (r₀ * s))) ^ 2 / (2 * v) = -(4 * lam) := by
        have : R₀ * s - c * (K * (r₀ * s)) = ω * s := by rw [hR0]; ring
        rw [this, mul_pow, ω2, s2]; field_simp; ring
      rw [e1, ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat, ← x4]
      calc _ = 2 * (L : ℝ≥0∞) * ENNReal.ofReal (Real.exp (-(4 * lam))) := by ring
        _ ≤ _ := by gcongr)
    (by
      rw [hM0, ← ENNReal.ofReal_natCast N, ← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      have : 1 + c * (r₀ * s) ≤ (1 + c * r₀) * N := by
        have := mul_le_mul_of_nonneg_left sN (mul_nonneg c0 r00.le)
        nlinarith
      calc _ ≤ A * ((1 + c * r₀) * N) := mul_le_mul_of_nonneg_left this A0
        _ = _ := by ring)
  refine ⟨N * q, ?_, act, wr, h.trans ?_⟩
  · have h1 := (Nat.ceil_lt_add_one (by positivity : 0 ≤ Q₀ * lam * ((p + 1) * N))).le
    have h2 : (q : ℝ) ≤ (Q₀ * (p + 1) + 2) * lam * N := by
      rw [hq]; push_cast
      have h4 := one_le_mul_of_one_le_of_one_le l1 N1
      have h5 : (Q₀ * (p + 1) + 2) * lam * N = Q₀ * lam * ((p + 1) * N) + 2 * (lam * N) := by ring
      rw [h5]; linarith
    have h3 : (Q₀ * (p + 1) + 2) ≤ ((D.toNNReal + (Q₀ * (p + 1) + 2).toNNReal : ℝ≥0) : ℝ) := by
      rw [NNReal.coe_add, Real.coe_toNNReal _ (by positivity)]
      linarith [NNReal.coe_nonneg D.toNNReal]
    push_cast
    calc (N : ℝ) * q ≤ N * ((Q₀ * (p + 1) + 2) * lam * N) := by gcongr
      _ = (Q₀ * (p + 1) + 2) * (N ^ 2 * lam) := by ring
      _ ≤ _ := by rw [mul_assoc (_ : ℝ) _ lam]; exact mul_le_mul_of_nonneg_right h3 (by positivity)
  · have e1 : ENNReal.ofReal (Real.exp (N * (p * (1 / ((p + 1) * N))))) ≤ e := by
      refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
      have : N * (p * (1 / ((p + 1) * N))) = p / (p + 1) := by field_simp
      rw [this, div_le_one p1]; linarith
    have e2 : e * e = ENNReal.ofReal (Real.exp 2) := by
      rw [he, ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add]; norm_num
    have xx : x ^ 3 ≤ x := by
      calc x ^ 3 = x * (x * x) := by ring
        _ ≤ x * (1 * 1) := by gcongr
        _ = x := by ring
    set F := full (hired E hv top mt) N (blank π (zero (N * q) : Sums k (N * q)))
    rw [x4]
    calc _ ≤ e * (e * F + N * (M₀ * N * (e * (N * (2 * L * x ^ 4 + x ^ 4))) + x ^ 4 + M₀ * N * (G * x ^ 4)) + N * N * (2 * L * x ^ 4 * (M₀ * N))) + N * (G * x ^ 4) := by gcongr
      _ = e * e * F + (e * ((N * x) ^ 3 * (M₀ * e * (2 * L + 1)) * x + (N * x) * x ^ 3 + (N * x) ^ 2 * (M₀ * G) * x ^ 2 + (N * x) ^ 3 * (2 * L * M₀) * x) + (N * x) * G * x ^ 3) := by ring
      _ ≤ e * e * F + (e * (1 * (M₀ * e * (2 * L + 1)) * x + 1 * x + 1 * (M₀ * G) * x + 1 * (2 * L * M₀) * x) + 1 * G * x) := by
          have xq : x ^ 2 ≤ x := by rw [sq]; exact (mul_le_mul_right x1 x).trans (mul_one x).le
          rw [Nx, one_pow, one_pow]; gcongr
      _ = ENNReal.ofReal (Real.exp 2) * F + D * x := by rw [e2, hD]; ring
      _ ≤ _ := by
          rw [div_eq_mul_inv]
          gcongr
          rw [ENNReal.coe_add, ENNReal.coe_toNNReal Dt]; exact le_self_add

/-- **So whoever goes by the equation on these states is within one log of ANY agent with the whole record**, from any normal belief. -/
theorem any_ways_near (hv : v ≠ 0) (hp : ∀ o, Continuous fun u => E.p u o) (hk : ∀ l o, Continuous fun u => E.key l u o) (hf : Continuous E.fare)
    {A : ℝ} (A0 : 0 ≤ A) (hA : ∀ w u, top w - E.pay w u ≤ A * (1 + ∑ i, |w i|)) (π : Measure (k → ℝ)) [ProbabilityTheory.IsGaussian π] :
    ∃ C : ℝ≥0, ∀ N : ℕ, 0 < N → ∃ Z : ℕ, (Z : ℝ) ≤ C * N ^ 2 * (1 + Real.log N) ∧ ∃ _ : IsProbabilityMeasure (blank π (zero Z : Sums k Z)),
      ∀ C' : Says (k → ℝ) (Sums k Z), Solves (hired E hv top mt) Set.univ C' → ∀ z : ℕ → ℝ≥0∞, (∀ m, 0 < z m) → ∀ act wr, Goes (hired E hv top mt) Set.univ C' z (blank π (zero Z : Sums k Z)) act wr →
        loses (hired E hv top mt) (blank π (zero Z : Sums k Z)) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal (Real.exp 2) * full (hired E hv top mt) N (blank π (zero Z : Sums k Z)) + C / N) + ∑ m ∈ range N, 2 * z m := by
  obtain ⟨a, a0, hπ⟩ := ProbabilityTheory.IsGaussian.exists_integrable_exp_sq π
  obtain ⟨C, hC⟩ := any_ways_enough E (mt := mt) hv hp hk hf A0 hA a0 hπ
  refine ⟨C, fun N hN => ?_⟩
  obtain ⟨Z, hZ, act', wr', h'⟩ := hC N hN
  have ip : IsProbabilityMeasure (blank π (zero Z : Sums k Z)) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  exact ⟨Z, hZ, ip, fun C' hC' z hz act wr h => by_one hC' hz h h'⟩
end Cut
end Hired

/-! ### A runner -/

section Runs
variable {k A E X : Type} [Fintype k] [DecidableEq k] [Fintype E] [MeasurableSpace E] [MeasurableSingletonClass E] [TopologicalSpace A] [TopologicalSpace X] {L : ℕ}
variable [SecondCountableTopology A] [MeasurableSpace A] [BorelSpace A] [CompactSpace A] [Nonempty A] {v : ℝ≥0}

lemma sums_card (Z : ℕ) : Nat.card (Sums k Z) = (2 * Z + 1) ^ (Fintype.card k + Fintype.card k ^ 2) := by
  rw [grid_card]; simp [sq]

/-- **A runner may keep `k + k²` whole numbers.** Known moves with kicks, acts from any compact set, each by all that went before in the episode, hidden linear pay believed normal, every act's pay seen through normal noise. The ways are a continuum of rules. There are states, `(2 Z + 1) ^ (k + k²)` of them with `Z ≤ C N² (1 + log N)`, on which the equation has a solution, some agent goes by it, and every such agent is within one log of ANY agent with the whole record. -/
theorem runner_near (R : OwnAnyWays.Runner k A E X) (hv : v ≠ 0) (π : Measure (k → ℝ)) [ProbabilityTheory.IsGaussian π] :
    ∃ (mt : Measurable (OwnAnyWays.most (R.body L))) (C : ℝ≥0), ∀ N : ℕ, 0 < N → ∃ Z : ℕ, (Z : ℝ) ≤ C * N ^ 2 * (1 + Real.log N) ∧ ∃ _ : IsProbabilityMeasure (blank π (zero Z : Sums k Z)),
      (∃ C' : Says (k → ℝ) (Sums k Z), Solves (hired (R.body L) hv _ mt) Set.univ C') ∧
      ∀ C' : Says (k → ℝ) (Sums k Z), Solves (hired (R.body L) hv _ mt) Set.univ C' → ∀ z : ℕ → ℝ≥0∞, (∀ m, 0 < z m) →
        (∃ act wr, Goes (hired (R.body L) hv _ mt) Set.univ C' z (blank π (zero Z : Sums k Z)) act wr) ∧
        ∀ act wr, Goes (hired (R.body L) hv _ mt) Set.univ C' z (blank π (zero Z : Sums k Z)) act wr →
          loses (hired (R.body L) hv _ mt) (blank π (zero Z : Sums k Z)) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal (Real.exp 2) * full (hired (R.body L) hv _ mt) N (blank π (zero Z : Sums k Z)) + C / N) + ∑ m ∈ range N, 2 * z m := by
  have hp : ∀ o, Continuous fun u => (R.body L).p u o := fun _ => continuous_const
  have hk : ∀ l o, Continuous fun u => (R.body L).key l u o := R.keyed_cont
  have hf : Continuous (R.body L).fare := R.toll_cont
  obtain ⟨K, hK⟩ := OwnAnyWays.within hp hk hf
  have mt := (OwnAnyWays.smooth hK hp hk hf).best.measurable
  have K0 : 0 ≤ K := (abs_nonneg _).trans (hK.2 (Classical.arbitrary _))
  obtain ⟨C, hC⟩ := any_ways_near (R.body L) (mt := mt) hv hp hk hf (A := 2 * K) (by positivity) (fun w u => by
    have h1 : OwnAnyWays.most (R.body L) w ≤ K * (1 + ∑ i, |w i|) := ciSup_le fun u => (le_abs_self _).trans (hK.size w u)
    have h2 := (abs_le.1 (hK.size w u)).1
    linarith) π
  refine ⟨mt, C, fun N hN => ?_⟩
  obtain ⟨Z, hZ, ip, h⟩ := hC N hN
  have : Nonempty (OneLineMemory.Rule (Sums k Z) (OwnAnyWays.Rule A E L)) := ⟨⟨fun _ => Classical.arbitrary _, measurable_const⟩⟩
  exact ⟨Z, hZ, ip, solution _ ⟨keep, trivial⟩, fun C' hC' z hz => ⟨agent_exists _ _ _ ⟨keep, trivial⟩ hz _, fun act wr hg => h C' hC' z hz act wr hg⟩⟩
end Runs

/-! ## One state space, one agent, for all `N` -/

section Vary
universe v
variable {W U : Type*} {O S : Type v} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [MeasurableSpace S]
variable {B : Body W U O} {π : Measure W} {ρ : Measure O} {lik : W × U × O → ℝ≥0∞}
variable [Finite U] [Nonempty U] [MeasurableSingletonClass U] [Countable S] [MeasurableSingletonClass S] [IsProbabilityMeasure π] [SFinite ρ]

/-- `claims`, where the roundings may grow finer as the life goes on, and nothing that may be shown is left out. -/
theorem claims_vary (hl : Measurable lik) (hs : ∀ w u, B.see (w, u) = ρ.withDensity fun o => lik (w, u, o)) (N : ℕ) {s₀ : S}
    (l : S → W → ℝ≥0∞) (ml : ∀ s, Measurable (l s)) (l0 : l s₀ = fun _ => 1) (up : S → U → O → S) (mup : ∀ s u, Measurable (up s u))
    (I : ℕ → S → Prop) (I0 : I 0 s₀) {c : ℕ → ℝ≥0∞} (c1 : ∀ m, 1 ≤ c m) (ct : ∀ m, c m ≠ ⊤)
    (step : ∀ m s u o, I m s → I (m + 1) (up s u o) ∧ ∃ a, a ≠ ⊤ ∧ (∀ w, l s w * lik (w, u, o) ≤ a * l (up s u o) w) ∧ ∀ w, a * l (up s u o) w ≤ c m * (l s w * lik (w, u, o))) :
    ∃ act wr, (∀ m x, ∃ u, (wr m : OneLineMemory.Rule (S × O) S).1 x = up x.1 u x.2) ∧ loses B (blank π s₀) act wr N ≤ (∏ m ∈ range N, c m) * full B N (blank π s₀) := by
  have pick : ∀ m s, ∃ u, ∫⁻ w, B.lack (w, u) * l s w ∂π + ∫⁻ o, ahead B π ρ lik (N - m - 1) (fun w => l s w * lik (w, u, o)) ∂ρ ≤ ahead B π ρ lik (N - m - 1 + 1) (l s) := fun m s => by
    obtain ⟨u, hu⟩ := exists_eq_ciInf_of_finite (f := fun u => ∫⁻ w, B.lack (w, u) * l s w ∂π + ∫⁻ o, ahead B π ρ lik (N - m - 1) (fun w => l s w * lik (w, u, o)) ∂ρ)
    exact ⟨u, hu.le⟩
  choose f hf using pick
  let act : ℕ → OneLineMemory.Rule S U := fun m => ⟨f m, measurable_of_countable _⟩
  let wr : ℕ → OneLineMemory.Rule (S × O) S := fun m => ⟨fun x => up x.1 (f m x.1) x.2, measurable_from_prod_countable_right fun s => mup s (f m s)⟩
  refine ⟨act, wr, fun m x => ⟨_, rfl⟩, ?_⟩
  have key : ∀ n m s, m + n = N → I m s → ∫⁻ w, toGo B act wr n m (w, s) * l s w ∂π ≤ (∏ j ∈ range n, c (m + j)) * ahead B π ρ lik n (l s) := fun n => by
    induction n with
    | zero => intro m s _ _; simp [toGo]
    | succ n ih =>
      intro m s hm hI
      obtain ⟨u, hu⟩ : ∃ u, u = f m s := ⟨_, rfl⟩
      have hf' := hf m s
      rw [show N - m - 1 = n by omega, ← hu] at hf'
      set P := ∏ j ∈ range n, c (m + 1 + j) with hP
      have Pt : P ≠ ⊤ := ENNReal.prod_ne_top fun j _ => ct _
      have P1 : 1 ≤ P := Finset.one_le_prod fun j _ => c1 _
      have eP : ∏ j ∈ range (n + 1), c (m + j) = P * c m := by
        rw [prod_range_succ', add_zero, hP]; congr 1; exact prod_congr rfl fun j _ => by rw [show m + (j + 1) = m + 1 + j by ring]
      have m1 : Measurable fun w => B.lack (w, u) * l s w := (B.meas.comp (by fun_prop)).mul (ml s)
      have mL : Measurable fun q : W × O => l s q.1 * lik (q.1, u, q.2) := ((ml s).comp measurable_fst).mul (hl.comp (by fun_prop))
      have mD : Measurable fun q : W × O => toGo B act wr n (m + 1) (q.1, up s u q.2) := (toGo_meas n _).comp (measurable_fst.prodMk ((mup s u).comp measurable_snd))
      have mk : ∀ w, Measurable fun o => lik (w, u, o) := fun w => hl.comp (by fun_prop)
      have e : ∫⁻ w, toGo B act wr (n + 1) m (w, s) * l s w ∂π = ∫⁻ w, B.lack (w, u) * l s w ∂π + ∫⁻ o, ∫⁻ w, toGo B act wr n (m + 1) (w, up s u o) * (l s w * lik (w, u, o)) ∂π ∂ρ := by
        rw [lintegral_lintegral_swap (f := fun o w => toGo B act wr n (m + 1) (w, up s u o) * (l s w * lik (w, u, o))) ((mD.mul mL).comp measurable_swap).aemeasurable, ← lintegral_add_left m1]
        refine lintegral_congr fun w => ?_
        have m2 : Measurable fun o => toGo B act wr n (m + 1) (w, up s u o) := mD.comp measurable_prodMk_left
        have : toGo B act wr (n + 1) m (w, s) = B.lack (w, u) + ∫⁻ o, lik (w, u, o) * toGo B act wr n (m + 1) (w, up s u o) ∂ρ := by
          rw [toGo]
          change B.lack (w, f m s) + ∫⁻ o, toGo B act wr n (m + 1) (w, up s (f m s) o) ∂B.see (w, f m s) = _
          rw [← hu, hs, lintegral_withDensity_eq_lintegral_mul _ (mk w) m2]; rfl
        have m5 : Measurable fun o => lik (w, u, o) * toGo B act wr n (m + 1) (w, up s u o) := (mk w).mul m2
        rw [this, add_mul, ← lintegral_mul_const _ m5]
        congr 1
        exact lintegral_congr fun o => by ring
      have each : ∀ o, ∫⁻ w, toGo B act wr n (m + 1) (w, up s u o) * (l s w * lik (w, u, o)) ∂π ≤ P * c m * ahead B π ρ lik n (fun w => l s w * lik (w, u, o)) := fun o => by
        obtain ⟨hI', a, ha, h1, h2⟩ := step m s u o hI
        have mt : Measurable fun w => toGo B act wr n (m + 1) (w, up s u o) := mD.comp measurable_prodMk_right
        calc _ ≤ ∫⁻ w, a * (toGo B act wr n (m + 1) (w, up s u o) * l (up s u o) w) ∂π := lintegral_mono fun w => by
              calc _ ≤ toGo B act wr n (m + 1) (w, up s u o) * (a * l (up s u o) w) := mul_le_mul_right (h1 w) _
                _ = _ := by ring
          _ = a * ∫⁻ w, toGo B act wr n (m + 1) (w, up s u o) * l (up s u o) w ∂π := lintegral_const_mul _ (mt.mul (ml _))
          _ ≤ a * (P * ahead B π ρ lik n (l (up s u o))) := mul_le_mul_right (ih (m + 1) _ (by omega) hI') _
          _ = P * (a * ahead B π ρ lik n (l (up s u o))) := by ring
          _ ≤ P * (c m * ahead B π ρ lik n (fun w => l s w * lik (w, u, o))) := mul_le_mul_right (ahead_le ha (ct m) n h2) _
          _ = _ := by ring
      rw [e, eP]
      refine (add_le_add (le_mul_of_one_le_left' (one_le_mul P1 (c1 m))) (lintegral_mono each)).trans ?_
      rw [lintegral_const_mul' _ _ (ENNReal.mul_ne_top Pt (ct m)), ← mul_add]
      exact mul_le_mul_right hf' _
  have h := key N 0 s₀ (zero_add N) I0
  simp only [l0, mul_one, zero_add] at h
  rw [loses_toGo]
  exact h.trans (mul_le_mul_right (ahead_blank hl hs N s₀) _)

variable {ι : Type} [Fintype ι]

/-- A clock, and whole numbers. After `m` episodes they count steps of `finer m`. -/
abbrev Book (ι : Type) := ℕ × (ι → ℤ)

/-- The step of the grid grows finer with the life, as `1 / m²`. -/
noncomputable def finer (ι : Type) [Fintype ι] (m : ℕ) : ℝ := 1 / ((Fintype.card ι + 1) * (m + 1) ^ 2)
lemma finer_pos (m : ℕ) : 0 < finer ι m := by unfold finer; positivity

/-- How much is written in a book. -/
noncomputable def weight (s : Book ι) : ℝ := ∑ i, |finer ι s.1 * s.2 i|

/-- **The writes that are allowed**: the clock goes on by one at most, and what is written grows by no more than the episode showed, `h o`, and one, for each number. That keeps the book small: the whole record can't be coded into it. Nothing here knows `N`. -/
def Slow {O : Type} [MeasurableSpace O] (h : O → ℝ) : Set (OneLineMemory.Rule (Book ι × O) (Book ι)) :=
  {g | ∀ s o, (g.1 (s, o)).1 ≤ s.1 + 1 ∧ weight (g.1 (s, o)) ≤ weight s + Fintype.card ι * (h o + 1)}

lemma slow_keep {O : Type} [MeasurableSpace O] {h : O → ℝ} (h0 : ∀ o, 0 ≤ h o) : (keep : OneLineMemory.Rule (Book ι × O) (Book ι)) ∈ Slow h := fun s o =>
  ⟨Nat.le_succ _, le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg _) (by linarith [h0 o]))⟩

lemma weight_nonneg (s : Book ι) : 0 ≤ weight s := sum_nonneg fun _ _ => abs_nonneg _
lemma weight_blank : weight ((0, 0) : Book ι) = 0 := by simp [weight]

lemma slow_asIf {O : Type} [MeasurableSpace O] {h : O → ℝ} {g : OneLineMemory.Rule (Book ι × O) (Book ι)} (hg : g ∈ Slow h) : asIf (0, 0) g ∈ Slow h := fun s o => by
  obtain ⟨h1, h2⟩ := hg (0, 0) o
  rw [weight_blank] at h2
  exact ⟨h1.trans (by change 0 + 1 ≤ _; omega), h2.trans (by linarith [weight_nonneg s])⟩

/-- **So the book stays small whoever writes it**: after `m` episodes that showed `o`, no number is beyond `(p + 1)² (m + 1)² (m + Σ h o)`. -/
theorem slow_small {O : Type} [MeasurableSpace O] {h : O → ℝ} (h0 : ∀ o, 0 ≤ h o) {wr : ℕ → OneLineMemory.Rule (Book ι × O) (Book ι)} (hw : ∀ m, wr m ∈ Slow h) {s : ℕ → Book ι} (s0 : s 0 = (0, 0)) {o : ℕ → O} (hs : ∀ m, s (m + 1) = (wr m).1 (s m, o m)) (m : ℕ) :
    (s m).1 ≤ m ∧ ∀ i, |((s m).2 i : ℝ)| ≤ (Fintype.card ι + 1) ^ 2 * (m + 1) ^ 2 * (m + ∑ j ∈ range m, h (o j)) := by
  have key : ∀ m, (s m).1 ≤ m ∧ weight (s m) ≤ Fintype.card ι * (m + ∑ j ∈ range m, h (o j)) := fun m => by
    induction m with
    | zero => rw [s0, weight_blank]; simp
    | succ m ih =>
      obtain ⟨h1, h2⟩ := hw m (s m) (o m)
      rw [← hs] at h1 h2
      refine ⟨h1.trans (by omega), h2.trans ?_⟩
      rw [sum_range_succ]; push_cast; linarith [ih.2]
  obtain ⟨h1, h2⟩ := key m
  refine ⟨h1, fun i => ?_⟩
  have h3 : |finer ι (s m).1 * (s m).2 i| ≤ weight (s m) := single_le_sum (f := fun i => |finer ι (s m).1 * (s m).2 i|) (fun _ _ => abs_nonneg _) (mem_univ i)
  rw [abs_mul, abs_of_pos (finer_pos _)] at h3
  have q0 : 0 ≤ weight (s m) := weight_nonneg _
  have p0 : (0 : ℝ) < Fintype.card ι + 1 := by positivity
  have h4 : |((s m).2 i : ℝ)| ≤ (Fintype.card ι + 1) * ((s m).1 + 1) ^ 2 * weight (s m) := by
    rw [finer, one_div, inv_mul_le_iff₀ (by positivity)] at h3; exact h3
  have h5 : (((s m).1 : ℝ) + 1) ^ 2 ≤ (m + 1) ^ 2 := by have : ((s m).1 : ℝ) ≤ m := by exact_mod_cast h1
                                                        gcongr
  have h6 : weight (s m) ≤ (Fintype.card ι + 1) * (m + ∑ j ∈ range m, h (o j)) := by
    have : 0 ≤ (m : ℝ) + ∑ j ∈ range m, h (o j) := add_nonneg (Nat.cast_nonneg _) (sum_nonneg fun _ _ => h0 _)
    linarith
  calc _ ≤ _ := h4
    _ ≤ (Fintype.card ι + 1) * (m + 1) ^ 2 * ((Fintype.card ι + 1) * (m + ∑ j ∈ range m, h (o j))) := by gcongr
    _ = _ := by ring

/-- What a finer and finer grid costs in all is a factor `e`, however long the life. -/
lemma finer_sum (N : ℕ) : ∑ m ∈ range N, Fintype.card ι * finer ι (m + 1) ≤ 1 := by
  have key : ∀ N : ℕ, ∑ m ∈ range N, Fintype.card ι * finer ι (m + 1) ≤ 1 - 1 / (N + 1 : ℝ) := fun N => by
    induction N with
    | zero => simp
    | succ N ih =>
      rw [sum_range_succ]
      have h1 : Fintype.card ι * finer ι (N + 1) ≤ 1 / (N + 1 : ℝ) - 1 / (N + 2) := by
        have p0 : (0 : ℝ) ≤ Fintype.card ι := Nat.cast_nonneg _
        have n0 : (0 : ℝ) ≤ N := Nat.cast_nonneg _
        have e1 : (1 : ℝ) / (N + 1) - 1 / (N + 2) = 1 / ((N + 1) * (N + 2)) := by field_simp; ring
        rw [e1, finer]; push_cast
        rw [mul_one_div, div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith [mul_nonneg p0 n0, mul_nonneg (mul_nonneg p0 n0) n0]
      push_cast
      have : (N : ℝ) + 1 + 1 = N + 2 := by ring
      rw [this]; linarith
  have := key N
  have : (0 : ℝ) ≤ 1 / (N + 1) := by positivity
  linarith

variable {W U : Type*} {O : Type} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O]
variable {B : Body W U O} {π : Measure W} {ρ : Measure O} {lik : W × U × O → ℝ≥0∞}
variable [Finite U] [Nonempty U] [MeasurableSingletonClass U] [IsProbabilityMeasure π] [SFinite ρ]

/-- Such writes, on the one state space, stand within a factor `e` of the whole record, for any `N`; and nothing is added. -/
theorem numbers_vary (hl : Measurable lik) (hs : ∀ w u, B.see (w, u) = ρ.withDensity fun o => lik (w, u, o)) (N : ℕ)
    {φ : ι → W → ℝ} (mφ : ∀ i, Measurable (φ i)) (φ1 : ∀ i w, |φ i w| ≤ 1) {T : ι → U → O → ℝ} (mT : ∀ i u, Measurable (T i u)) {g : U → O → ℝ≥0∞} (gt : ∀ u o, g u o ≠ ⊤)
    (hlik : ∀ w u o, lik (w, u, o) = g u o * ENNReal.ofReal (Real.exp (∑ i, φ i w * T i u o))) {h : O → ℝ} (hT : ∀ i u o, |T i u o| ≤ h o) :
    ∃ act wr, (∀ m, wr m ∈ Slow h) ∧ loses B (blank π ((0, 0) : Book ι)) act wr N ≤ ENNReal.ofReal (Real.exp 1) * full B N (blank π ((0, 0) : Book ι)) := by
  set p : ℝ := (Fintype.card ι : ℝ) with hp
  have p0 : 0 ≤ p := Nat.cast_nonneg _
  let l : Book ι → W → ℝ≥0∞ := fun s w => ENNReal.ofReal (Real.exp (∑ i, φ i w * (finer ι s.1 * s.2 i)))
  let up : Book ι → U → O → Book ι := fun s u o => (s.1 + 1, fun i => round ((finer ι s.1 * s.2 i + T i u o) / finer ι (s.1 + 1)))
  have off : ∀ s u o i, |finer ι (s.1 + 1) * ((up s u o).2 i : ℝ) - (finer ι s.1 * s.2 i + T i u o)| ≤ finer ι (s.1 + 1) / 2 := fun s u o i => by
    have d0 := finer_pos (ι := ι) (s.1 + 1)
    have h1 := abs_sub_round ((finer ι s.1 * s.2 i + T i u o) / finer ι (s.1 + 1))
    have e1 : finer ι (s.1 + 1) * ((up s u o).2 i : ℝ) - (finer ι s.1 * s.2 i + T i u o) = finer ι (s.1 + 1) * (round ((finer ι s.1 * s.2 i + T i u o) / finer ι (s.1 + 1)) - (finer ι s.1 * s.2 i + T i u o) / finer ι (s.1 + 1)) := by
      simp only [up]; field_simp
    rw [e1, abs_mul, abs_of_pos d0, abs_sub_comm]
    calc _ ≤ finer ι (s.1 + 1) * (1 / 2) := by gcongr
      _ = _ := by ring
  obtain ⟨act, wr, hw, h'⟩ := claims_vary (B := B) (π := π) hl hs N (s₀ := ((0, 0) : Book ι)) l (fun s => by
      have : Measurable fun w => ∑ i, φ i w * (finer ι s.1 * s.2 i) := Finset.measurable_sum _ fun i _ => (mφ i).mul_const _
      exact (Real.measurable_exp.comp this).ennreal_ofReal) (by funext w; simp [l]) up (fun s u => by
      refine measurable_const.prodMk (Measurable.of_eval fun i => ?_)
      have : (fun o => round ((finer ι s.1 * s.2 i + T i u o) / finer ι (s.1 + 1))) = fun o => ⌊(finer ι s.1 * s.2 i + T i u o) / finer ι (s.1 + 1) + 1 / 2⌋ := by funext o; exact round_eq _
      rw [this]; exact floor_meas.comp (((measurable_const.add (mT i u)).div_const _).add_const _))
    (fun m s => s.1 = m) rfl (c := fun m => ENNReal.ofReal (Real.exp (p * finer ι (m + 1))))
    (fun m => by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.one_le_exp (mul_nonneg p0 (finer_pos _).le))) (fun _ => ENNReal.ofReal_ne_top) (by
      rintro m s u o rfl
      set d := finer ι (s.1 + 1) with hd
      have near : ∀ w, |∑ i, φ i w * (d * ((up s u o).2 i : ℤ)) - (∑ i, φ i w * (finer ι s.1 * s.2 i) + ∑ i, φ i w * T i u o)| ≤ p * (d / 2) := fun w => by
        rw [← sum_add_distrib, ← sum_sub_distrib]
        refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ (d / 2) fun i _ => ?_).trans (by rw [nsmul_eq_mul]; rfl))
        have e1 : φ i w * (d * ((up s u o).2 i : ℤ)) - (φ i w * (finer ι s.1 * s.2 i) + φ i w * T i u o) = φ i w * (d * ((up s u o).2 i : ℤ) - (finer ι s.1 * s.2 i + T i u o)) := by ring
        rw [e1, abs_mul]
        calc _ ≤ 1 * (d / 2) := mul_le_mul (φ1 i w) (off s u o i) (abs_nonneg _) zero_le_one
          _ = _ := by ring
      refine ⟨rfl, g u o * ENNReal.ofReal (Real.exp (p * (d / 2))), ENNReal.mul_ne_top (gt u o) ENNReal.ofReal_ne_top, fun w => ?_, fun w => ?_⟩
      · rw [hlik]; simp only [l]
        rw [mul_left_comm, mul_assoc]
        refine mul_le_mul_right ?_ _
        rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add, ← Real.exp_add]
        refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
        have h1 := (abs_le.1 (near w)).1
        change _ ≤ p * (d / 2) + ∑ i, φ i w * (d * ((up s u o).2 i : ℤ))
        linarith
      · rw [hlik]; simp only [l]
        rw [mul_left_comm _ (g u o), mul_left_comm _ (g u o), mul_assoc]
        refine mul_le_mul_right ?_ _
        rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add, ← Real.exp_add, ← Real.exp_add]
        refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
        have h1 := (abs_le.1 (near w)).2
        change p * (d / 2) + ∑ i, φ i w * (d * ((up s u o).2 i : ℤ)) ≤ _
        linarith)
  refine ⟨act, wr, fun m s o => ?_, h'.trans (mul_le_mul_left ?_ _)⟩
  · obtain ⟨u, hu⟩ := hw m (s, o)
    rw [hu]
    refine ⟨le_rfl, ?_⟩
    calc weight (up s u o) ≤ ∑ i, (|finer ι s.1 * s.2 i| + (h o + 1)) := sum_le_sum fun i _ => by
          have h1 := abs_le.1 (off s u o i)
          have h2 : finer ι (s.1 + 1) ≤ 1 := by
            rw [finer, div_le_one (by positivity)]
            exact one_le_mul_of_one_le_of_one_le (by linarith [p0]) (one_le_pow₀ (by push_cast; linarith [(Nat.cast_nonneg s.1 : (0 : ℝ) ≤ _)]))
          have h3 := abs_le.1 (hT i u o)
          have h4 := abs_le.1 (le_refl |finer ι s.1 * s.2 i|)
          change |finer ι (s.1 + 1) * ((up s u o).2 i : ℝ)| ≤ _
          rw [abs_le]; constructor <;> linarith [h1.1, h1.2, h3.1, h3.2, h4.1, h4.2]
      _ = _ := by rw [sum_add_distrib, sum_const, card_univ, nsmul_eq_mul]; rfl
  · rw [← ENNReal.ofReal_prod_of_nonneg fun _ _ => (Real.exp_nonneg _), ← Real.exp_sum]
    exact ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (finer_sum N))
end Vary

section All
variable {k U O : Type} [Fintype k] [DecidableEq k] [MeasurableSpace U] [Fintype O] [MeasurableSpace O] [MeasurableSingletonClass O] {L : ℕ}
variable (E : PricedEpisodes.Body k U O L) {v : ℝ≥0} [TopologicalSpace U] [CompactSpace U] [Nonempty U] [OpensMeasurableSpace U]
variable {top : (k → ℝ) → ℝ} {mt : Measurable top}

/-- How much an episode showed: its pays, all together. -/
def heard (c : ℝ) (x : O × (Fin L → ℝ)) : ℝ := c * (1 + ∑ l, |x.2 l|)

lemma adds_heard (v : ℝ≥0) {K r : ℝ} (r0 : 0 ≤ r) (K0 : 0 ≤ K) (hK : ∀ (l : Fin L) u o i, |E.key l u o i| ≤ K) (i) (u : U) (x : O × (Fin L → ℝ)) : |adds E v r i u x| ≤ heard (r / v * K + r ^ 2 / (2 * v) * (L * (K * K))) x := by
  have y0 : 0 ≤ ∑ l, |x.2 l| := sum_nonneg fun _ _ => abs_nonneg _
  have a1 : 0 ≤ r / v * K := by positivity
  have a2 : 0 ≤ r ^ 2 / (2 * v) * (L * (K * K)) := by positivity
  rcases i with i | j
  · have h1 : |adds E v r (Sum.inl i) u x| ≤ r / v * K * ∑ l, |x.2 l| := by
      simp only [adds, Sum.elim_inl]
      rw [abs_mul, abs_of_nonneg (by positivity), mul_assoc, mul_sum]
      gcongr
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun l _ => ?_)
      rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hK l u _ i) (abs_nonneg _)
    unfold heard; nlinarith [mul_nonneg a2 y0]
  · have h1 : |adds E v r (Sum.inr j) u x| ≤ r ^ 2 / (2 * v) * (L * (K * K)) := by
      simp only [adds, Sum.elim_inr]
      rw [abs_mul, abs_neg, abs_of_nonneg (by positivity)]
      gcongr
      refine (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ (K * K) fun l _ => ?_).trans (by simp))
      rw [abs_mul]; exact mul_le_mul (hK l u _ _) (hK l u _ _) (abs_nonneg _) K0
    unfold heard; nlinarith [mul_nonneg a2 y0, mul_nonneg a1 y0]

/-- **One state space and one agent for all `N`.** A clock and `k + k²` whole numbers; the writes let the book grow by no more than the episodes showed, so after `m` episodes it is about `3 (k + k²) log₂ m` bits (`slow_small`). Whoever goes by the equation with these states and writes is, for every `N` at once, within one log of ANY agent with the whole record, and nothing is added. The hidden numbers are bounded here, the belief is any; the ways are any compact set. -/
theorem one_for_all (hv : v ≠ 0) (hp : ∀ o, Continuous fun u => E.p u o) (hk : ∀ l o, Continuous fun u => E.key l u o) (hf : Continuous E.fare)
    {A : ℝ} (A0 : 0 ≤ A) (hA : ∀ w u, top w - E.pay w u ≤ A * (1 + ∑ i, |w i|)) {π : Measure (k → ℝ)} [IsProbabilityMeasure π] {r : ℝ} (r0 : 0 < r) (hπ : π (kept_worlds k r)ᶜ = 0) :
    ∃ c : ℝ, 0 ≤ c ∧ ∃ _ : IsProbabilityMeasure (blank π ((0, 0) : Book (k ⊕ k × k))), ∀ C : Says (k → ℝ) (Book (k ⊕ k × k)), Solves (hired E hv top mt) (Slow (heard c)) C → ∀ z : ℕ → ℝ≥0∞, (∀ m, 0 < z m) → ∀ act wr,
      Goes (hired E hv top mt) (Slow (heard c)) C z (blank π ((0, 0) : Book (k ⊕ k × k))) act wr → ∀ N : ℕ,
        loses (hired E hv top mt) (blank π ((0, 0) : Book (k ⊕ k × k))) act wr N ≤ 3 * (1 + (2 : ℝ≥0) * logs N) * (ENNReal.ofReal (Real.exp 2) * full (hired E hv top mt) N (blank π ((0, 0) : Book (k ⊕ k × k)))) + ∑ m ∈ range N, 2 * z m := by
  obtain ⟨K, K0, hK⟩ : ∃ K : ℝ, 0 ≤ K ∧ ∀ (l : Fin L) u o i, |E.key l u o i| ≤ K := by
    have h : ∀ j : Fin L × O, ∃ b, ∀ u, ‖E.key j.1 u j.2‖ ≤ b := fun j => by
      obtain ⟨b, hb⟩ := (isCompact_range (hk j.1 j.2).norm).bddAbove
      exact ⟨b, fun u => hb ⟨u, rfl⟩⟩
    choose b hb using h
    refine ⟨∑ j, |b j|, sum_nonneg fun _ _ => abs_nonneg _, fun l u o i => ?_⟩
    exact (norm_le_pi_norm (E.key l u o) i).trans ((hb (l, o) u).trans ((le_abs_self _).trans (single_le_sum (f := fun j => |b j|) (fun _ _ => abs_nonneg _) (mem_univ (l, o)))))
  have v0 : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.2 hv
  set c : ℝ := r / v * K + r ^ 2 / (2 * v) * (L * (K * K)) with hc
  have c0 : 0 ≤ c := by positivity
  have ip : IsProbabilityMeasure (blank π ((0, 0) : Book (k ⊕ k × k))) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  have hh0 : ∀ x : O × (Fin L → ℝ), 0 ≤ heard c x := fun x => mul_nonneg c0 (add_nonneg zero_le_one (sum_nonneg fun _ _ => abs_nonneg _))
  refine ⟨c, c0, ip, fun C hC z hz act wr hg N => ?_⟩
  set B := hired E hv top mt with hB
  set s₀ : Book (k ⊕ k × k) := (0, 0) with hs0
  rcases N.eq_zero_or_pos with rfl | hN
  · simp [loses]
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  have one : ∀ η : ℝ≥0, 0 < η → ∃ act' wr', (∀ m, wr' m ∈ Slow (heard c)) ∧ loses B (blank π s₀) act' wr' N ≤ ENNReal.ofReal (Real.exp 2) * full B N (blank π s₀) + η := fun η hη => by
    set m₀ : ℝ := Fintype.card k * (K * r) with hm0
    have m00 : 0 ≤ m₀ := by positivity
    set M : ℝ≥0∞ := ENNReal.ofReal (A * (1 + Fintype.card k * r)) with hM
    set Q : ℝ≥0∞ := ENNReal.ofReal (Real.exp 1) * (N * (M * (ENNReal.ofReal (Real.exp 1) * (N * 2)) + 1)) with hQ
    have Qt : Q ≠ ⊤ := by rw [hQ, hM]; finiteness
    set τ : ℝ := η / (Q.toNNReal + 1) with hτ
    have τ0 : 0 < τ := by have : (0 : ℝ) < η := hη
                          positivity
    have Qτ : Q * ENNReal.ofReal τ ≤ η := by
      rw [← ENNReal.coe_toNNReal Qt, ← ENNReal.ofReal_coe_nnreal, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_coe_nnreal]
      refine ENNReal.ofReal_le_ofReal ?_
      rw [hτ, mul_div_assoc', div_le_iff₀ (by positivity)]
      have : (0 : ℝ) ≤ η := η.2
      nlinarith
    set y : ℝ := √(2 * v * (2 * L / τ)) with hy
    have y2 : y ^ 2 = 2 * v * (2 * L / τ) := Real.sq_sqrt (by positivity)
    have R0 : 0 ≤ m₀ + y := by positivity
    have rare : ∀ w u, shown E v (back r w, u) (wild O L (m₀ + y)) ≤ ENNReal.ofReal τ := fun w u => by
      refine (wild_rare E hv (fun o l => means_le E hK (back_le r0.le w) u o l) (by linarith [Real.sqrt_nonneg (2 * v * (2 * L / τ))])).trans ?_
      rw [add_sub_cancel_left, neg_div, y2, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
      refine ENNReal.ofReal_le_ofReal ?_
      have e1 : 2 * v * (2 * L / τ) / (2 * v) = 2 * L / τ := by field_simp
      rw [e1, Real.exp_neg]
      have h1 : 1 + 2 * L / τ ≤ Real.exp (2 * L / τ) := by linarith [Real.add_one_le_exp (2 * L / τ)]
      have h2 : (0 : ℝ) < Real.exp (2 * L / τ) := Real.exp_pos _
      have h3 : 2 * L ≤ τ * Real.exp (2 * L / τ) := by
        have h4 : τ * (1 + 2 * L / τ) = τ + 2 * L := by field_simp
        have h5 := mul_le_mul_of_nonneg_left h1 τ0.le
        linarith
      rw [← mul_assoc, ← div_eq_mul_inv, div_le_iff₀ h2]; linarith
    obtain ⟨n, way, near, mn, h⟩ := thinned E (top := top) hv hp hk hf R0 (κ := 1 / N) (by positivity) τ0 rare
    have mw : Measurable way := measurable_of_countable _
    set B' := thin B (back_meas r) mw with hB'
    have small : ∀ w : k → ℝ, (∀ i, |w i| ≤ r) → ∀ u, B.lack (w, u) ≤ M := fun w hw u => by
      refine (ENNReal.ofReal_le_ofReal ((hA w u).trans ?_))
      gcongr
      exact (sum_le_card_nsmul _ _ r fun i _ => hw i).trans (by rw [nsmul_eq_mul]; rfl)
    have hM' : ∀ x, B'.lack x ≤ M := fun x => small _ (back_le r0.le x.1) _
    obtain ⟨act', wr', hw', h1⟩ := numbers_vary (B := B') (π := π) (ρ := base O L v) (lik := fun x : (k → ℝ) × Fin (n + 1) × (O × (Fin L → ℝ)) => odds E v (back r x.1, way x.2.1, x.2.2))
      ((odds_meas E v).comp (f := fun x : (k → ℝ) × Fin (n + 1) × (O × (Fin L → ℝ)) => (back r x.1, way x.2.1, x.2.2)) ((by have := back_meas (k := k) r; fun_prop))) (fun w d => shown_density E v _ _) N
      (φ := told_of r) (told_meas r) (told_le r0) (T := fun i d x => adds E v r i (way d) x) (fun i d => adds_meas E v r i _)
      (g := fun d x => ENNReal.ofReal (E.p (way d) x.1)) (fun _ _ => ENNReal.ofReal_ne_top) (fun w d x => by simp only [odds]; rw [expo_sums E r0])
      (h := heard c) (fun i d x => adds_heard E v r0.le K0 hK i (way d) x)
    refine ⟨through mw act', wr', hw', ?_⟩
    have cut : (blank π s₀) (Prod.fst ⁻¹' (kept_worlds k r)ᶜ) = 0 := by
      rw [blank, Measure.map_apply (by fun_prop) (measurable_fst (kept_meas r).compl)]; exact hπ
    have h2 := near_full (B := B) (B' := B') (A := kept_worlds k r) (c₁ := ENNReal.ofReal (Real.exp (1 / N))) (d₁ := ENNReal.ofReal τ + ENNReal.ofReal τ) (ε := ENNReal.ofReal τ) (M := M) (t := 0) mn
      (fun w hw u => by change B.lack (back r w, _) ≤ _; rw [back_id hw]; exact (h w hw u).1)
      (fun w hw u F hF K hK => by change ∫⁻ o, F o ∂B.see (back r w, _) ≤ _; rw [back_id hw]; exact (h w hw u).2 F hF K hK)
      (kept_meas r) (by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (Real.one_le_exp (by positivity))) ENNReal.ofReal_ne_top hM' (fun w hw u => small w hw u) N (c := 1) (d := 0) le_rfl ENNReal.one_ne_top (blank π s₀) (blank π s₀)
      (fun F _ K _ _ => by rw [one_mul, mul_zero, add_zero]) cut.le
    have e1 : ENNReal.ofReal (Real.exp (1 / N)) ^ N = ENNReal.ofReal (Real.exp 1) := by
      rw [← ENNReal.ofReal_pow (Real.exp_nonneg _), ← Real.exp_natCast_mul]; congr 2; field_simp
    rw [e1, one_mul, zero_add, mul_zero, add_zero] at h2
    have h3 := loses_through (B := B) (B' := B') (A := kept_worlds k r) mw (kept_meas r) (fun w hw x => by change _ = B.lack (back r w, _); rw [back_id hw]) (fun w hw x => by change _ = B.see (back r w, _); rw [back_id hw])
      (Λ := fun w => ENNReal.ofReal (A * (1 + ∑ i, |w i|))) (fun w u => ENNReal.ofReal_le_ofReal (hA w u)) (π := π) s₀ act' wr' N
    rw [setLIntegral_measure_zero _ _ hπ, mul_zero, add_zero] at h3
    have e2 : ENNReal.ofReal (Real.exp 1) * ENNReal.ofReal (Real.exp 1) = ENNReal.ofReal (Real.exp 2) := by
      rw [← ENNReal.ofReal_mul (Real.exp_nonneg _), ← Real.exp_add]; norm_num
    refine h3.trans (h1.trans ((mul_le_mul_right h2 _).trans ?_))
    rw [mul_add, ← mul_assoc, e2]
    refine add_le_add le_rfl (le_trans (le_of_eq ?_) Qτ)
    rw [hQ]; ring
  refine ENNReal.le_of_forall_pos_le_add fun η hη _ => ?_
  set q : ℝ≥0∞ := 3 * (1 + (2 : ℝ≥0) * logs N) with hq
  have qt : q ≠ ⊤ := by rw [hq, logs]; finiteness
  have q1 : 0 < q.toNNReal + 1 := by positivity
  obtain ⟨act', wr', hw', h1⟩ := one (η / (q.toNNReal + 1)) (by positivity)
  have h2 := near_states (act' := act') (wr' := wr') (slow_keep hh0) (fun g hg => slow_asIf hg) hC hz hg hw' N
  have h3 : q * ((η / (q.toNNReal + 1) : ℝ≥0) : ℝ≥0∞) ≤ η := by
    have h4 : ∀ t : ℝ≥0, (t : ℝ≥0∞) * ((η / (t + 1) : ℝ≥0) : ℝ≥0∞) ≤ η := fun t => by
      rw [← ENNReal.coe_mul, ENNReal.coe_le_coe, mul_div_assoc', div_le_iff₀ (by positivity), mul_comm]
      gcongr; exact le_self_add
    exact (congrArg (· * _) (ENNReal.coe_toNNReal qt).symm).le.trans (h4 _)
  calc _ ≤ _ := h2
    _ = q * loses B (blank π s₀) act' wr' N + ∑ m ∈ range N, 2 * z m := by
        rw [hq]; congr 1
        · ring
        · exact sum_congr rfl fun m _ => (two_mul _).symm
    _ ≤ q * (ENNReal.ofReal (Real.exp 2) * full B N (blank π s₀) + ((η / (q.toNNReal + 1) : ℝ≥0) : ℝ≥0∞)) + ∑ m ∈ range N, 2 * z m := by gcongr
    _ ≤ (q * (ENNReal.ofReal (Real.exp 2) * full B N (blank π s₀)) + η) + ∑ m ∈ range N, 2 * z m := by rw [mul_add]; gcongr
    _ = _ := by ring
end All

/-! ## Between `.18 d` and `d` bits -/

section Lower
variable {S : Type} [MeasurableSpace S] [Fintype S] [MeasurableSingletonClass S]
variable {d : ℕ} {β : ℝ} {h0 : 0 ≤ β} {h1 : β ≤ 1}

lemma agree_all {d : ℕ} (θ : ℝ) (x : Bits d) : ((2 : ℝ) ^ d)⁻¹ * ∑ w, Real.exp (θ * agree w x) = Real.cosh θ ^ d := by
  have e : ∑ w : Bits d, Real.exp (θ * agree w x) = ∏ j : Fin d, ∑ b : Bool, Real.exp (θ * if x j = b then 1 else -1) := by
    rw [Finset.prod_univ_sum, Fintype.piFinset_univ]
    exact sum_congr rfl fun w _ => by rw [agree, mul_sum, Real.exp_sum]
  have e2 : ∀ j, ∑ b : Bool, Real.exp (θ * if x j = b then (1 : ℝ) else -1) = 2 * Real.cosh θ := fun j => by
    rw [Real.cosh_eq]; cases x j <;> simp <;> ring_nf
  rw [e, prod_congr rfl fun j _ => e2 j, prod_const, card_univ, Fintype.card_fin, mul_pow, ← mul_assoc, inv_mul_cancel₀ (by positivity), one_mul]

/-- **A state that is short of `d` bits by a share `a` loses a share of every episode**, whatever law it has with the world: `(a log 2 - e^(-2θ)) / (2 θ)` for any `θ`. -/
theorem short_cert (hd : 0 < d) {a θ : ℝ} (hθ : 0 < θ) (hS : Real.log (Fintype.card S) ≤ (1 - a) * d * Real.log 2) (ν : Measure (Bits d × S)) [IsProbabilityMeasure ν] (hν : ν.map Prod.fst = coins d) :
    ENNReal.ofReal ((a * Real.log 2 - Real.exp (-(2 * θ))) / (2 * θ)) ≤ cert (bits d β h0 h1) ν := by
  rcases le_total ((a * Real.log 2 - Real.exp (-(2 * θ))) / (2 * θ)) 0 with g | g
  · rw [ENNReal.ofReal_of_nonpos g]; exact zero_le
  refine le_iInf fun u => ?_
  have d0 : (0 : ℝ) < d := by exact_mod_cast hd
  have Sn : Nonempty S := by
    by_contra h
    have := not_nonempty_iff.1 h
    exact absurd (measure_univ (μ := ν)) (by rw [Measure.eq_zero_of_isEmpty ν]; simp)
  have K0 : (0 : ℝ) < Fintype.card S := by exact_mod_cast Fintype.card_pos
  set K : ℝ := (Fintype.card S : ℝ) with hK
  have ch := Real.cosh_pos θ
  set lc := Real.log (Real.cosh θ) with hlc
  have lc1 : lc ≤ θ - Real.log 2 + Real.exp (-(2 * θ)) := by
    have e : Real.cosh θ = Real.exp θ / 2 * (1 + Real.exp (-(2 * θ))) := by
      have : Real.exp θ * Real.exp (-(2 * θ)) = Real.exp (-θ) := by rw [← Real.exp_add]; congr 1; ring
      rw [Real.cosh_eq]; linear_combination -(1 / 2) * this
    have p := Real.exp_pos (-(2 * θ))
    rw [hlc, e, Real.log_mul (by positivity) (by positivity), Real.log_div (by positivity) (by norm_num), Real.log_exp]
    linarith [Real.log_le_sub_one_of_pos (by positivity : 0 < 1 + Real.exp (-(2 * θ)))]
  set c : ℝ := 2 * θ * d with hc
  have c0 : 0 < c := by positivity
  let t : S → Bits d → ℝ := fun s w => Real.exp (θ * agree w (u.1 s).2.2 - d * lc) / K
  have t0 : ∀ s w, 0 ≤ t s w := fun s w => by positivity
  let G : Bits d → ℝ := fun w => ∑ s, t s w
  have G0 : ∀ w, 0 ≤ G w := fun w => sum_nonneg fun s _ => t0 s w
  have mean : ∫⁻ x, ENNReal.ofReal (G x.1 / c) ∂ν ≤ ENNReal.ofReal (1 / c) := by
    have m1 : Measurable fun w : Bits d => ENNReal.ofReal (G w / c) := measurable_of_countable _
    rw [← lintegral_map m1 measurable_fst, hν, lint_coins, ← ENNReal.ofReal_sum_of_nonneg fun w _ => div_nonneg (G0 w) c0.le]
    have e2 : ((2 : ℝ≥0∞) ^ d)⁻¹ = ENNReal.ofReal ((2 : ℝ) ^ d)⁻¹ := by
      rw [ENNReal.ofReal_inv_of_pos (by positivity), ENNReal.ofReal_pow (by norm_num)]; simp
    rw [e2, ← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [← sum_div, ← mul_div_assoc]
    refine div_le_div_of_nonneg_right ?_ c0.le
    simp only [G]
    rw [sum_comm, mul_sum]
    refine le_of_eq ?_
    calc _ = ∑ _s : S, 1 / K := sum_congr rfl fun s _ => by
          have h := agree_all θ (u.1 s).2.2
          have e3 : Real.exp (d * lc) = Real.cosh θ ^ d := by rw [Real.exp_natCast_mul, hlc, Real.exp_log ch]
          simp only [t, Real.exp_sub]
          rw [← sum_div, ← sum_div, ← mul_div_assoc, ← mul_div_assoc, h, e3, div_self (by positivity)]
      _ = 1 := by rw [sum_const, card_univ, nsmul_eq_mul, ← hK]; field_simp
  have each : ∀ x : Bits d × S, ENNReal.ofReal ((a * Real.log 2 - Real.exp (-(2 * θ))) / (2 * θ)) + ENNReal.ofReal (1 / c) ≤ (bits d β h0 h1).lack (x.1, u.1 x.2) + ENNReal.ofReal (G x.1 / c) := fun x => by
    obtain ⟨w, s⟩ := x
    set y := agree w (u.1 s).2.2 with hy
    have yd : -(d : ℝ) ≤ y := by
      rw [hy, agree]
      calc -(d : ℝ) = ∑ _j : Fin d, (-1 : ℝ) := by simp
        _ ≤ _ := sum_le_sum fun j _ => by split_ifs <;> norm_num
    have low : ENNReal.ofReal ((1 - y / d) / 2) ≤ (bits d β h0 h1).lack (w, u.1 s) := by
      by_cases k : (u.1 s).1 = true
      · have : (bits d β h0 h1).lack (w, u.1 s) = ENNReal.ofReal 1 := by simp [bits, k]
        rw [this]; refine ENNReal.ofReal_le_ofReal ?_
        have : -1 ≤ y / d := by rw [le_div_iff₀ d0]; linarith
        linarith
      · rw [← wrong_agree hd]; simp [bits, k]
    have g2 : 1 + (θ * y - d * lc - Real.log K) ≤ G w := by
      refine le_trans ?_ (single_le_sum (f := fun s => t s w) (fun s _ => t0 s w) (mem_univ s))
      have e : t s w = Real.exp (θ * y - d * lc - Real.log K) := by
        simp only [t]; rw [Real.exp_sub (θ * _ - d * lc), Real.exp_log K0]
      rw [e, add_comm]; exact Real.add_one_le_exp _
    have g3 : (a * Real.log 2 - Real.exp (-(2 * θ))) / (2 * θ) + 1 / c ≤ (1 - y / d) / 2 + G w / c := by
      have e1 : (a * Real.log 2 - Real.exp (-(2 * θ))) / (2 * θ) + 1 / c = (d * (a * Real.log 2 - Real.exp (-(2 * θ))) + 1) / c := by rw [hc]; field_simp
      have e2 : (1 - y / d) / 2 + G w / c = (θ * (d - y) + G w) / c := by rw [hc]; field_simp
      rw [e1, e2]
      refine div_le_div_of_nonneg_right ?_ c0.le
      have := mul_le_mul_of_nonneg_left lc1 d0.le
      nlinarith
    rw [← ENNReal.ofReal_add g (by positivity)]
    exact (ENNReal.ofReal_le_ofReal g3).trans (ENNReal.ofReal_add_le.trans (add_le_add low le_rfl))
  have h := lintegral_mono each (μ := ν)
  have m2 : Measurable fun x : Bits d × S => (bits d β h0 h1).lack (x.1, u.1 x.2) := (bits d β h0 h1).meas.comp (way_meas u)
  rw [lintegral_const, measure_univ, mul_one, lintegral_add_left m2] at h
  exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 (h.trans (add_le_add le_rfl mean))

/-- **So `d` bits are needed, not `.18 d`**: for any share `a` there is a part `ε` of an episode, of `a` alone, that every agent on no more than `2 ^ ((1 - a) d)` states loses in each episode, for all `d`; the best loses of the order of `d log N` in all. -/
theorem short_fails {a : ℝ} (a0 : 0 < a) : ∃ ε : ℝ, 0 < ε ∧ ∀ (d : ℕ), 0 < d → ∀ (β : ℝ) (h0 : 0 ≤ β) (h1 : β ≤ 1) (S : Type) [MeasurableSpace S] [Fintype S] [MeasurableSingletonClass S],
    (Fintype.card S : ℝ) ≤ 2 ^ ((1 - a) * d) → ∀ (s₀ : S) act wr (N : ℕ), N * ENNReal.ofReal ε ≤ loses (bits d β h0 h1) (blank (coins d) s₀) act wr N := by
  have l2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  obtain ⟨θ, hθ, h⟩ : ∃ θ : ℝ, 0 < θ ∧ Real.exp (-(2 * θ)) ≤ a * Real.log 2 / 2 := by
    refine ⟨1 / (a * Real.log 2), by positivity, ?_⟩
    have h1 := Real.add_one_le_exp (2 * (1 / (a * Real.log 2)))
    rw [Real.exp_neg, inv_le_comm₀ (Real.exp_pos _) (by positivity)]
    calc (a * Real.log 2 / 2)⁻¹ = 2 * (1 / (a * Real.log 2)) := by field_simp
      _ ≤ _ := by linarith
  have al : 0 < a * Real.log 2 := by positivity
  refine ⟨(a * Real.log 2 - Real.exp (-(2 * θ))) / (2 * θ), div_pos (by linarith) (by positivity), ?_⟩
  intro d hd β h0 h1 S _ _ _ hS s₀ act wr N
  have ip : IsProbabilityMeasure (blank (coins d) s₀) := (Measure.isProbabilityMeasure_map_iff (by fun_prop)).2 inferInstance
  have K0 : (0 : ℝ) < Fintype.card S := by exact_mod_cast Fintype.card_pos_iff.2 ⟨s₀⟩
  have hS' : Real.log (Fintype.card S) ≤ (1 - a) * d * Real.log 2 := by
    rw [← Real.log_rpow (by norm_num)]; exact Real.log_le_log K0 hS
  rw [loses, ← nsmul_eq_mul, ← card_range N, ← sum_const, card_range]
  exact sum_le_sum fun m _ => (short_cert hd hθ hS' _ (lived_world (blank_fst (coins d) s₀) m)).trans (iInf_le _ _)
end Lower

/-! ## Roundings -/

section Rounding
variable {δ : ℝ} {x : ℕ → ℝ} {s : ℕ → ℤ}

/-- A sum on a grid, each addend rounded to the nearest step, is off by half a step an addend at most: that is `δ / 2` of the mean, early or late. -/
theorem off_by (hδ : 0 < δ) (s0 : s 0 = 0) (hs : ∀ m, s (m + 1) = s m + round (x m / δ)) (m : ℕ) : |δ * s m - ∑ j ∈ range m, x j| ≤ m * (δ / 2) := by
  induction m with
  | zero => simp [s0]
  | succ m ih =>
    have h1 := abs_sub_round (x m / δ)
    have e : δ * (s (m + 1) : ℝ) - ∑ j ∈ range (m + 1), x j = (δ * s m - ∑ j ∈ range m, x j) - δ * (x m / δ - round (x m / δ)) := by
      rw [hs, sum_range_succ]; push_cast; field_simp; ring
    rw [e]
    refine (abs_sub _ _).trans ?_
    rw [abs_mul, abs_of_pos hδ]
    have := mul_le_mul_of_nonneg_left h1 hδ.le
    push_cast; linarith

/-- **And it can be all of that**: answers of less than half a step each leave the sum where it was for ever. So the roundings do add up, in any one record, and new answers don't wash them out: an old rounding weighs as much as an old answer. -/
theorem never_moves (hδ : 0 < δ) (s0 : s 0 = 0) (hs : ∀ m, s (m + 1) = s m + round (x m / δ)) (hx : ∀ m, |x m| < δ / 2) (m : ℕ) : s m = 0 := by
  induction m with
  | zero => exact s0
  | succ m ih =>
    have h := abs_lt.1 (hx m)
    have : round (x m / δ) = 0 := by
      rw [round_eq_zero_iff]
      constructor
      · rw [le_div_iff₀ hδ]; linarith
      · rw [div_lt_iff₀ hδ]; linarith
    rw [hs, ih, this, add_zero]
end Rounding

end Checks
end EnoughBits
end Bamdp

#print axioms Bamdp.EnoughBits.Checks.near_full
#print axioms Bamdp.EnoughBits.Checks.loses_through
#print axioms Bamdp.EnoughBits.Checks.numbers_own
#print axioms Bamdp.EnoughBits.Checks.net
#print axioms Bamdp.EnoughBits.Checks.lint_shown
#print axioms Bamdp.EnoughBits.Checks.expo_sums
#print axioms Bamdp.EnoughBits.Checks.thinned
#print axioms Bamdp.EnoughBits.Checks.sums_do
#print axioms Bamdp.EnoughBits.Checks.any_ways_enough
#print axioms Bamdp.EnoughBits.Checks.any_ways_near
#print axioms Bamdp.EnoughBits.Checks.sums_card
#print axioms Bamdp.EnoughBits.Checks.runner_near
#print axioms Bamdp.EnoughBits.Checks.claims_vary
#print axioms Bamdp.EnoughBits.Checks.slow_small
#print axioms Bamdp.EnoughBits.Checks.one_for_all
#print axioms Bamdp.EnoughBits.Checks.short_cert
#print axioms Bamdp.EnoughBits.Checks.short_fails
#print axioms Bamdp.EnoughBits.Checks.off_by
#print axioms Bamdp.EnoughBits.Checks.never_moves
