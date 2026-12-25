import Mathlib.Tactic
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.MeasureTheory.Integral.Average
import Mathlib.MeasureTheory.Integral.DominatedConvergence
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Skills that have to be practised before they pay

`I` skills, one practised per episode. Practice number `k` of skill `i` shows an outcome and loses pay by a law that may depend on the world, on `i` and on `k`.
A skill moves only when it is practised. Agents choose from everything seen.

**Any prior, skills tied together in any way.**
* `practice_ratio`: spending the same expected loss on every skill (chance as 1 / predicted loss of the next practice) loses at most `K` times what any agent
  loses, `K` the number of skills. The loss of a practice may be any bounded function of world, skill and `k`, such as (best pay of the world) - (pay).
* `forecast_needed`: an agent that sees only the losses of the next `h + 1` practices of each skill, `h` fixed in advance, has no factor below `K`, even if all courses are certain and it
  knows the number of episodes `N`. `N` is chosen after `h` and is very large. So only a look-ahead fixed in advance is excluded; one that grows with `N` is not.

**Independent skills.** The price of a skill is the least (expected loss) / (expected length) over all finite stretches of practice, both discounted; a stretch may stop on what it
sees (`price_mul_le`, `price_tight`, together `price_isGLB`). This is the Gittins index, written for loss. The rule practises a skill of least price.
* `cheapest_optimal`: with discount and no last episode no agent loses less.
* `practice_const`, `practice_const_exp`: with `N` episodes and skills that practice never makes worse, the rule with discount `N / (N + 1)` loses at most
  `1 + (1 + 1/N)^(N-1) < 1 + e` times what any agent loses, however many skills. Loss is against the best pay of the world in every episode.
* `at_least_two`: the constant is at least 2, for every `N`. So it lies between 2 and `1 + e`; an exact search up to `N = 16` found 2.000 and never more (computed, not proved).
  Practice must not harm: with harm the search found the ratio `N + 1` (at `N = 4` and `6`).
* `no_pay`: when practice takes about `N` episodes the bound allows a rule that earns 0 in every episode where another agent earns at least `N / e` in all.
* `drawn_unbounded`: for pay lost in one episode Thompson sampling has no such factor, though it has the factor 2 for mistakes (Sellke and Valiant, arXiv 2607.12389).
* `investment_price`: a skill that costs 1 for `M` practices and is free from then on has price at most `1 - β^M`, though its next practice loses 1.

Proof of the optimum. `debt x h`: the most that can be saved on a skill if practice is sold at `x` each. Any agent pays at least the highest price each practised skill has had
(`fee_step`), the rule at most the highest least price it has met (`low_step`), and on one tape the second list is the first in order, or less (`low_le_fee`).

What it does not say.
* `practice_const` measures loss against a fixed level per world, the best pay at any stage of any skill. Practice that a fully informed agent would need too counts as loss for everyone.
  Against the best total pay in `N` episodes this rule has no factor. The bound is of use when practice takes a small part of the life (`no_pay`).
* The price needs the belief about whole courses. Nothing here says how to get it.
* `cheapest_optimal` and `practice_const` need independent skills. All results need that practising one skill leaves the others as they are. `practice_const` also needs that practice
  never makes a skill worse. That is about the mean loss given the type of the skill, not about the pay realised, which noise moves both ways.
* Agents act without lots, except in `forecast_needed`. A bound against each value of the lots is a bound against their mean; this step is in Lean for `practice_ratio` only
  (`practice_ratio_lots`).
* Countably many outcomes, bounded loss, finitely many skills.

The index theorem is Gittins's; the charging argument follows Weber's. That the index rule with discount `1 - 1/T` does nearly as well over `T` episodes as over a random life of mean `T`,
the first half of `practice_const`, is Lemma B.2 of Farias and Gutin, Optimistic Gittins Indices (Operations Research 70(6), 2022), there for the regret of ordinary bandits with factor 4.
`forecast_needed` with `N` told, `price_isGLB`, `no_pay` and `at_least_two` were found in review. No claim that anything here is new.
-/

open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice


/-! ### Courses on a tape -/

section Tape
variable {Ω I O : Type*}

/-- How often skill `i` was practised in the history `H` (newest entry first). -/
noncomputable def tries (i : I) : List (I × O) → ℕ
  | [] => 0
  | e :: H => tries i H + if e.1 = i then 1 else 0

/-- World `ω` agrees with everything in `H`. `y i k ω` is what practice number `k` of skill `i` shows. -/
def fits (y : I → ℕ → Ω → O) (ω : Ω) : List (I × O) → Prop
  | [] => True
  | e :: H => fits y ω H ∧ y e.1 (tries e.1 H) ω = e.2

/-- The history of agent `σ` in world `ω` after `t` episodes. -/
noncomputable def hist (y : I → ℕ → Ω → O) (σ : List (I × O) → I) (ω : Ω) : ℕ → List (I × O)
  | 0 => []
  | t + 1 => (σ (hist y σ ω t), y (σ (hist y σ ω t)) (tries (σ (hist y σ ω t)) (hist y σ ω t)) ω) :: hist y σ ω t

/-- What `f` charges agent `σ` in episode `t`: the charge depends on world, skill, and how often the skill was practised before. -/
noncomputable def paid {R : Type*} (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → R) (σ : List (I × O) → I) (ω : Ω) (t : ℕ) : R :=
  f (σ (hist y σ ω t)) (tries (σ (hist y σ ω t)) (hist y σ ω t)) ω

variable {y : I → ℕ → Ω → O} {σ : List (I × O) → I} {ω ω' : Ω} {H : List (I × O)}

lemma hist_length (t : ℕ) : (hist y σ ω t).length = t := by
  induction t with
  | zero => rfl
  | succ t ih => simp [hist, ih]

lemma fits_hist (t : ℕ) : fits y ω (hist y σ ω t) := by
  induction t with
  | zero => trivial
  | succ t ih => exact ⟨ih, rfl⟩

lemma sum_tries [Fintype I] : ∑ i, tries i H = H.length := by
  induction H with
  | nil => simp [tries]
  | cons e H ih => simp [tries, Finset.sum_add_distrib, ih]

lemma tries_step (i : I) (t : ℕ) :
    tries i (hist y σ ω (t + 1)) = tries i (hist y σ ω t) + if σ (hist y σ ω t) = i then 1 else 0 := rfl

lemma tries_mono (i : I) : Monotone fun t => tries i (hist y σ ω t) :=
  monotone_nat_of_le_succ fun t => by rw [tries_step]; exact Nat.le_add_right _ _

/-- Before a skill has count `k + 1` it was practised at count `k`. -/
lemma visit_of_lt {i : I} {k : ℕ} : ∀ {t : ℕ}, k < tries i (hist y σ ω t) →
    ∃ s < t, σ (hist y σ ω s) = i ∧ tries i (hist y σ ω s) = k
  | 0, h => absurd h (Nat.not_lt_zero _)
  | t + 1, h => by
    by_cases h1 : k < tries i (hist y σ ω t)
    · obtain ⟨s, hs, h2⟩ := visit_of_lt h1; exact ⟨s, hs.trans t.lt_succ_self, h2⟩
    · rw [tries_step] at h
      by_cases h2 : σ (hist y σ ω t) = i
      · rw [ite_eq_left h2] at h; exact ⟨t, t.lt_succ_self, h2, by omega⟩
      · rw [ite_eq_right h2] at h; omega

lemma fits_agree {i : I} {k : ℕ} : ∀ {H : List (I × O)}, fits y ω H → fits y ω' H → k < tries i H → y i k ω = y i k ω'
  | [], _, _, h => absurd h (Nat.not_lt_zero _)
  | e :: H, h1, h2, h => by
    by_cases h3 : k < tries i H
    · exact fits_agree h1.1 h2.1 h3
    · simp only [tries] at h
      by_cases h4 : e.1 = i
      · rw [ite_eq_left h4] at h; obtain rfl : k = tries i H := by omega
        subst h4; exact h1.2.trans h2.2.symm
      · rw [ite_eq_right h4] at h; omega

/-- Worlds that agree on `H` give the same play until the first practice that `H` has not covered. -/
lemma hist_agree (h : fits y ω H) (h' : fits y ω' H) : ∀ {t : ℕ},
    (∀ s < t, tries (σ (hist y σ ω s)) (hist y σ ω s) < tries (σ (hist y σ ω s)) H) → hist y σ ω t = hist y σ ω' t
  | 0, _ => rfl
  | t + 1, hs => by
    have h1 := hist_agree h h' fun s h2 => hs s (h2.trans t.lt_succ_self)
    rw [hist, hist, ← h1, fits_agree h h' (hs t t.lt_succ_self)]

/-- The competitor's first practice outside `H` is of a skill that `H` settles, at exactly the count `H` has. -/
lemma first_uncovered [Fintype I] {N : ℕ} (hN : H.length < N) :
    ∃ b, ∀ ω, fits y ω H → ∃ t < N, σ (hist y σ ω t) = b ∧ tries b (hist y σ ω t) = tries b H := by
  have hex : ∀ ω, ∃ t, t < N ∧ tries (σ (hist y σ ω t)) H ≤ tries (σ (hist y σ ω t)) (hist y σ ω t) := by
    intro ω
    obtain ⟨i, -, hi⟩ : ∃ i ∈ Finset.univ, tries i H < tries i (hist y σ ω N) :=
      Finset.exists_lt_of_sum_lt (by rw [sum_tries, sum_tries, hist_length]; exact hN)
    obtain ⟨s, hs, h1, h2⟩ := visit_of_lt hi
    exact ⟨s, hs, by rw [h1, h2]⟩
  by_cases hω : ∃ ω, fits y ω H
  · obtain ⟨ω, hω⟩ := hω
    obtain ⟨h1, h2⟩ := Nat.find_spec (hex ω)
    have hmin : ∀ s < Nat.find (hex ω), tries (σ (hist y σ ω s)) (hist y σ ω s) < tries (σ (hist y σ ω s)) H := by
      intro s hs; by_contra h3; exact Nat.find_min (hex ω) hs ⟨hs.trans h1, not_lt.1 h3⟩
    refine ⟨σ (hist y σ ω (Nat.find (hex ω))), fun ω' h' => ⟨_, h1, by rw [← hist_agree hω h' hmin], ?_⟩⟩
    rw [← hist_agree hω h' hmin]
    refine le_antisymm (not_lt.1 fun h3 => ?_) h2
    obtain ⟨s, hs, h4, h5⟩ := visit_of_lt h3
    have := hmin s hs; rw [h4, h5] at this; exact lt_irrefl _ this
  · exact ⟨σ [], fun ω h => absurd ⟨ω, h⟩ hω⟩

end Tape

/-! ### Equal spending, any prior -/

section Ratio
variable {Ω I O : Type*} [MeasurableSpace Ω] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]

/-- Expected charge over `n` more episodes from history `H`, on the worlds that fit `H`, of an agent that practises skill `i` with chance `p H i`. -/
noncomputable def risk (μ : Measure Ω) (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (p : List (I × O) → I → ℝ≥0∞) :
    ℕ → List (I × O) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, H => ∑ i, p H i * (∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ + ∑' o, risk μ y f p n ((i, o) :: H))

/-- The rule: the same expected loss is spent on every skill, so the chances go as 1 / (predicted loss). -/
structure Balanced (μ : Measure Ω) (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (p : List (I × O) → I → ℝ≥0∞) : Prop where
  one : ∀ H, ∑ i, p H i = 1
  same : ∀ H i j, p H i * ∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ ≤ p H j * ∫⁻ ω in {ω | fits y ω H}, f j (tries j H) ω ∂μ

variable {μ : Measure Ω} {y : I → ℕ → Ω → O} {f : I → ℕ → Ω → ℝ≥0∞} {p : List (I × O) → I → ℝ≥0∞}

lemma fits_meas (hy : ∀ i k, Measurable (y i k)) (H : List (I × O)) : MeasurableSet {ω | fits y ω H} := by
  induction H with
  | nil => exact MeasurableSet.univ
  | cons e H ih => exact ih.inter (hy _ _ (measurableSet_singleton e.2))

lemma split_outcome (hy : ∀ i k, Measurable (y i k)) (H : List (I × O)) (i : I) (g : Ω → ℝ≥0∞) :
    ∑' o, ∫⁻ ω in {ω | fits y ω ((i, o) :: H)}, g ω ∂μ = ∫⁻ ω in {ω | fits y ω H}, g ω ∂μ := by
  rw [← lintegral_iUnion (fun o => fits_meas hy _)]
  · congr 2; ext ω; simp [fits]
  · intro o o' h; refine Set.disjoint_left.2 fun ω h1 h2 => h (h1.2.symm.trans h2.2)

/-- `Balanced` can be met for any bounded loss. -/
theorem balanced_exists [Nonempty I] [IsFiniteMeasure μ] {B : ℝ≥0∞} (hB : B ≠ ⊤) (hf : ∀ i k ω, f i k ω ≤ B) :
    ∃ p, Balanced μ y f p := by
  classical
  have key : ∀ L : I → ℝ≥0∞, (∀ i, L i ≠ ⊤) → ∃ q : I → ℝ≥0∞, ∑ i, q i = 1 ∧ ∀ i j, q i * L i ≤ q j * L j := by
    intro L hL
    by_cases h0 : ∃ i, L i = 0
    · obtain ⟨i, hi⟩ := h0
      refine ⟨fun j => if j = i then 1 else 0, by simp, fun a b => ?_⟩
      by_cases ha : a = i
      · subst ha; simp [hi]
      · simp [ha]
    · push Not at h0
      have h1 : ∑ i, (L i)⁻¹ ≠ 0 := by
        obtain ⟨i⟩ := ‹Nonempty I›
        intro h; exact ENNReal.inv_ne_zero.2 (hL i) (Finset.sum_eq_zero_iff.1 h i (Finset.mem_univ i))
      have h2 : ∑ i, (L i)⁻¹ ≠ ⊤ := ENNReal.sum_ne_top.2 fun i _ => ENNReal.inv_ne_top.2 (h0 i)
      refine ⟨fun i => (L i)⁻¹ * (∑ j, (L j)⁻¹)⁻¹, by rw [← Finset.sum_mul, ENNReal.mul_inv_cancel h1 h2], fun a b => le_of_eq ?_⟩
      rw [mul_right_comm, mul_right_comm (L b)⁻¹, ENNReal.inv_mul_cancel (h0 a) (hL a), ENNReal.inv_mul_cancel (h0 b) (hL b)]
  have hfin : ∀ (H : List (I × O)) i, ∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ ≠ ⊤ := fun H i =>
    ((lintegral_mono fun ω => hf i _ ω).trans_lt (by rw [lintegral_const]; exact ENNReal.mul_lt_top hB.lt_top (measure_lt_top _ _))).ne
  choose q h1 h2 using fun H : List (I × O) => key _ (hfin H)
  exact ⟨q, h1, h2⟩

/-- Charges of the competitor's practice that the counts `c` do not cover. -/
noncomputable def rest (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (σ : List (I × O) → I) (N : ℕ) (c : I → ℕ) (ω : Ω) : ℝ≥0∞ :=
  ∑ t ∈ Finset.range N, if c (σ (hist y σ ω t)) ≤ tries (σ (hist y σ ω t)) (hist y σ ω t) then paid y f σ ω t else 0

lemma rest_anti {σ : List (I × O) → I} {N : ℕ} {c c' : I → ℕ} (h : ∀ i, c i ≤ c' i) (ω : Ω) : rest y f σ N c' ω ≤ rest y f σ N c ω := by
  refine Finset.sum_le_sum fun t _ => ?_
  split_ifs with h1 h2 h2
  · exact le_rfl
  · exact absurd ((h _).trans h1) h2
  · exact zero_le
  · exact le_rfl

lemma rest_step {σ : List (I × O) → I} {N : ℕ} {b : I} {o : O} {H : List (I × O)} {ω : Ω}
    (h : ∃ t < N, σ (hist y σ ω t) = b ∧ tries b (hist y σ ω t) = tries b H) :
    f b (tries b H) ω + rest y f σ N (fun i => tries i ((b, o) :: H)) ω ≤ rest y f σ N (fun i => tries i H) ω := by
  obtain ⟨t, ht, h1, h2⟩ := h
  have ht' := Finset.mem_range.2 ht
  rw [rest, rest, ← Finset.add_sum_erase _ _ ht', ← Finset.add_sum_erase _ _ ht', ← add_assoc]
  refine add_le_add ?_ (Finset.sum_le_sum fun s _ => ?_)
  · have h3 : ¬ tries (σ (hist y σ ω t)) ((b, o) :: H) ≤ tries (σ (hist y σ ω t)) (hist y σ ω t) := by
      rw [h1, h2]; simp [tries]
    rw [ite_eq_right h3, add_zero, ite_eq_left (by rw [h1, h2]), paid, h1, h2]
  · split_ifs with h3 h4 h4
    · exact le_rfl
    · exact absurd ((Nat.le_add_right _ _).trans h3) h4
    · exact zero_le
    · exact le_rfl

lemma risk_le (hy : ∀ i k, Measurable (y i k)) (hf : ∀ i k, Measurable (f i k)) (hp : Balanced μ y f p) (σ : List (I × O) → I) (N : ℕ) :
    ∀ n H, n + H.length ≤ N → risk μ y f p n H ≤ Fintype.card I * ∫⁻ ω in {ω | fits y ω H}, rest y f σ N (fun i => tries i H) ω ∂μ
  | 0, H, _ => by simp [risk]
  | n + 1, H, hn => by
    obtain ⟨b, hb⟩ := first_uncovered (y := y) (σ := σ) (H := H) (N := N) (by omega)
    set K : ℝ≥0∞ := (Fintype.card I : ℝ≥0∞)
    set L : I → ℝ≥0∞ := fun i => ∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ with hL
    set R : ℝ≥0∞ := ∫⁻ ω in {ω | fits y ω H}, rest y f σ N (fun i => tries i H) ω ∂μ
    set R' : I → ℝ≥0∞ := fun i => ∫⁻ ω in {ω | fits y ω H}, rest y f σ N (fun j => tries j H + if i = j then 1 else 0) ω ∂μ with hR'
    have h1 : ∀ i, ∑' o, risk μ y f p n ((i, o) :: H) ≤ K * R' i := by
      intro i
      calc _ ≤ ∑' o, K * ∫⁻ ω in {ω | fits y ω ((i, o) :: H)}, rest y f σ N (fun j => tries j H + if i = j then 1 else 0) ω ∂μ :=
            tsum_le_tsum fun o => risk_le hy hf hp σ N n ((i, o) :: H) (by simp; omega)
        _ = _ := by rw [ENNReal.tsum_mul_left, split_outcome hy]
    have h2 : ∀ i, R' i ≤ R := fun i => lintegral_mono fun ω => rest_anti (fun j => Nat.le_add_right _ _) ω
    have h3 : L b + R' b ≤ R := by
      rw [hL, hR']; dsimp only
      rw [← lintegral_add_left (hf _ _)]
      refine setLIntegral_mono' (fits_meas hy H) fun ω hω => ?_
      exact rest_step (o := y b 0 ω) (hb ω hω)
    have h4 : ∑ i, p H i * L i ≤ K * (p H b * L b) := by
      refine (Finset.sum_le_card_nsmul _ _ _ fun i _ => hp.same H i b).trans ?_
      rw [nsmul_eq_mul, Finset.card_univ]
    calc risk μ y f p (n + 1) H = ∑ i, p H i * L i + ∑ i, p H i * ∑' o, risk μ y f p n ((i, o) :: H) := by
          rw [risk, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => mul_add _ _ _
      _ ≤ K * (p H b * L b) + ∑ i, p H i * (K * R' i) := add_le_add h4 (Finset.sum_le_sum fun i _ => mul_le_mul_right (h1 i) _)
      _ = K * (p H b * (L b + R' b)) + ∑ i ∈ Finset.univ.erase b, p H i * (K * R' i) := by
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ b)]; ring
      _ ≤ K * (p H b * R) + ∑ i ∈ Finset.univ.erase b, p H i * (K * R) := by
          gcongr with i; exact h2 i
      _ = ∑ i, p H i * (K * R) := by rw [← Finset.add_sum_erase _ _ (Finset.mem_univ b)]; ring
      _ = K * R := by rw [← Finset.sum_mul, hp.one, one_mul]

/-- Practice number `k` of skill `i` may have its own law and its own loss, tied to anything else in the world: the rule still loses at most
`K` times what any agent loses. -/
theorem practice_ratio [IsProbabilityMeasure μ] (hy : ∀ i k, Measurable (y i k)) (hf : ∀ i k, Measurable (f i k)) (hp : Balanced μ y f p)
    (σ : List (I × O) → I) (N : ℕ) :
    risk μ y f p N [] ≤ Fintype.card I * ∫⁻ ω, ∑ t ∈ Finset.range N, paid y f σ ω t ∂μ := by
  simpa [rest, tries, fits] using risk_le hy hf hp σ N N [] (by simp)

/-- The same against an agent that draws lots `s`. -/
theorem practice_ratio_lots [IsProbabilityMeasure μ] {S : Type*} [MeasurableSpace S] {ν : Measure S} [IsProbabilityMeasure ν]
    (hy : ∀ i k, Measurable (y i k)) (hf : ∀ i k, Measurable (f i k)) (hp : Balanced μ y f p) (σ : S → List (I × O) → I) (N : ℕ) :
    risk μ y f p N [] ≤ Fintype.card I * ∫⁻ s, ∫⁻ ω, ∑ t ∈ Finset.range N, paid y f (σ s) ω t ∂μ ∂ν := by
  rw [← lintegral_const_mul' _ _ (ENNReal.natCast_ne_top _)]
  calc _ = ∫⁻ _, risk μ y f p N [] ∂ν := by simp
    _ ≤ _ := lintegral_mono fun s => practice_ratio hy hf hp (σ s) N

/-- `risk` and `paid` are one yardstick: for an agent without draws they agree. -/
theorem risk_eq (hy : ∀ i k, Measurable (y i k)) (hf : ∀ i k, Measurable (f i k)) (σ : List (I × O) → I) (N : ℕ) :
    risk μ y f (fun H i => if i = σ H then 1 else 0) N [] = ∫⁻ ω, ∑ t ∈ Finset.range N, paid y f σ ω t ∂μ := by
  have key : ∀ n H, (∀ ω, fits y ω H → hist y σ ω H.length = H) →
      risk μ y f (fun H i => if i = σ H then 1 else 0) n H = ∫⁻ ω in {ω | fits y ω H}, ∑ t ∈ Finset.range n, paid y f σ ω (H.length + t) ∂μ := by
    intro n
    induction n with
    | zero => intro H _; simp [risk]
    | succ n ih =>
      intro H hH
      have h1 : ∀ o ω, fits y ω ((σ H, o) :: H) → hist y σ ω ((σ H, o) :: H).length = (σ H, o) :: H := by
        intro o ω h; rw [List.length_cons, hist, hH ω h.1, h.2]
      rw [risk, Finset.sum_eq_single (σ H) (fun i _ hi => by simp [hi]) (by simp), ite_eq_left rfl, one_mul,
        tsum_congr fun o => ih _ (h1 o)]
      simp only [List.length_cons]
      rw [split_outcome hy, ← lintegral_add_left (hf _ _)]
      refine setLIntegral_congr_fun (fits_meas hy H) fun ω hω => ?_
      rw [Finset.sum_range_succ', add_comm, paid, add_zero, hH ω hω]
      exact congrArg (· + _) (Finset.sum_congr rfl fun t _ => by rw [add_assoc, add_comm 1 t])
  simpa [fits] using key N [] fun ω _ => rfl

end Ratio


/-! ### Rules that see only the losses a few practices ahead -/

section Forecast
variable {I : Type*} [Fintype I]

/-- Known courses: a practice costs 1, except that skill `j` is free once practised `M` times. -/
noncomputable def ripe (j : I) (M : ℕ) (i : I) (k : ℕ) : ℝ := if i = j ∧ M ≤ k then 0 else 1

/-- An agent that at each episode sees, for every skill, the losses of its next `h + 1` practices, and remembers all it saw. -/
noncomputable def look (h : ℕ) (l : I → ℕ → ℝ) (R : List (I → Fin (h + 1) → ℝ) → I) : ℕ → (I → ℕ) × List (I → Fin (h + 1) → ℝ)
  | 0 => (fun _ => 0, [])
  | t + 1 =>
    let c := (look h l R t).1
    let H := (fun i (d : Fin (h + 1)) => l i (c i + d)) :: (look h l R t).2
    (fun i => c i + if R H = i then 1 else 0, H)

/-- The skill it practises in episode `t`. -/
noncomputable def pick (h : ℕ) (l : I → ℕ → ℝ) (R : List (I → Fin (h + 1) → ℝ) → I) (t : ℕ) : I := R (look h l R (t + 1)).2

/-- Its loss over `N` episodes. -/
noncomputable def lookLoss (h : ℕ) (l : I → ℕ → ℝ) (R : List (I → Fin (h + 1) → ℝ) → I) (N : ℕ) : ℝ :=
  ∑ t ∈ Finset.range N, l (pick h l R t) ((look h l R t).1 (pick h l R t))

variable {h : ℕ} {l : I → ℕ → ℝ} {R : List (I → Fin (h + 1) → ℝ) → I} {j : I} {M : ℕ}

lemma look_step (t : ℕ) (i : I) : (look h l R (t + 1)).1 i = (look h l R t).1 i + if pick h l R t = i then 1 else 0 := rfl

lemma look_mono (i : I) : Monotone fun t => (look h l R t).1 i := monotone_nat_of_le_succ fun t => by rw [look_step]; exact Nat.le_add_right _ _

lemma look_sum (t : ℕ) : ∑ i, (look h l R t).1 i = t := by
  induction t with
  | zero => simp [look]
  | succ t ih => simp [look_step, Finset.sum_add_distrib, ih]

/-- Until skill `j` is within `h` practices of being free, the agent plays as if nothing ever became free. -/
lemma look_same {m : ℕ} : ∀ {t : ℕ}, (∀ s < t, (look h (fun _ _ => 1) R s).1 j < m) → look h (ripe j (m + h)) R t = look h (fun _ _ => 1) R t
  | 0, _ => rfl
  | t + 1, hs => by
    have ih := look_same fun s h1 => hs s (h1.trans t.lt_succ_self)
    have h1 := hs t t.lt_succ_self
    have h2 : (fun i (d : Fin (h + 1)) => ripe j (m + h) i ((look h (fun _ _ => 1) R t).1 i + d)) = fun _ _ => 1 := by
      funext i d
      rw [ripe, ite_eq_right]
      rintro ⟨rfl, h3⟩
      have := d.isLt; omega
    simp only [look, ih, h2]

lemma ripe_nonneg (i : I) (k : ℕ) : 0 ≤ ripe j M i k := by rw [ripe]; split_ifs <;> norm_num

lemma loss_ge (m N : ℕ) : ∑ t ∈ Finset.range N, (if (look h (fun _ _ => 1) R t).1 j < m then (1 : ℝ) else 0) ≤ lookLoss h (ripe j (m + h)) R N := by
  refine Finset.sum_le_sum fun t _ => ?_
  split_ifs with h1
  · have h2 := look_same (R := R) (h := h) (m := m) (j := j) (t := t) fun s hs => (look_mono j hs.le).trans_lt h1
    rw [ripe, h2, ite_eq_right]
    rintro ⟨h3, h4⟩; rw [h3] at h4; omega
  · exact ripe_nonneg _ _

/-- The agent that only practises `j` loses at most `M`. -/
lemma known_loss (N : ℕ) : ∑ t ∈ Finset.range N, ripe j M j t ≤ M := by
  calc _ ≤ ∑ t ∈ Finset.range N, (if t < M then (1 : ℝ) else 0) := Finset.sum_le_sum fun t _ => by
        rw [ripe]
        by_cases h1 : t < M
        · rw [ite_eq_left h1]; split_ifs <;> norm_num
        · rw [ite_eq_right h1, ite_eq_left ⟨rfl, not_lt.1 h1⟩]
    _ = ((Finset.range N).filter (· < M)).card := by rw [Finset.sum_ite]; simp
    _ ≤ M := by
        exact_mod_cast (Finset.card_le_card (t := Finset.range M) fun t ht => Finset.mem_range.2 (Finset.mem_filter.1 ht).2).trans (Finset.card_range M).le

lemma inv_sq_tail (n B : ℕ) : 1 / ((n : ℝ) + 1) - 1 / ((B : ℝ) + 1) ≤ ∑ m ∈ Finset.range B, if n < m + 1 then 1 / ((m : ℝ) + 1) ^ 2 else 0 := by
  induction B with
  | zero =>
    have : 1 / ((n : ℝ) + 1) ≤ 1 := by rw [div_le_one (by positivity)]; linarith [n.cast_nonneg (α := ℝ)]
    simpa using this
  | succ B ih =>
    rw [Finset.sum_range_succ]; push_cast
    split_ifs with h1
    · have h2 : 1 / ((B : ℝ) + 1) - 1 / ((B : ℝ) + 1 + 1) ≤ 1 / ((B : ℝ) + 1) ^ 2 := by
        rw [div_sub_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith [B.cast_nonneg (α := ℝ)]
      linarith
    · have h2 : 1 / ((n : ℝ) + 1) ≤ 1 / ((B : ℝ) + 1 + 1) := by
        apply one_div_le_one_div_of_le (by positivity)
        have : B + 1 ≤ n := by omega
        have : ((B : ℝ) + 1) ≤ n := by exact_mod_cast this
        linarith
      have h3 : (0 : ℝ) ≤ ∑ m ∈ Finset.range B, if n < m + 1 then 1 / ((m : ℝ) + 1) ^ 2 else 0 :=
        Finset.sum_nonneg fun m _ => by split_ifs <;> positivity
      linarith

/-- The counts of an agent without news, weighed over the possible places and sizes of the investment. -/
lemma spread [Nonempty I] (n : ℕ → I → ℕ) (hn : ∀ t, ∑ i, n t i = t) (B : ℕ) :
    (Fintype.card I : ℝ) ^ 2 * (Real.log (B + 1) - 1) ≤
      ∑ j : I, ∑ m ∈ Finset.range B, 1 / ((m : ℝ) + 1) ^ 2 * ∑ t ∈ Finset.range (Fintype.card I * B), if n t j < m + 1 then (1 : ℝ) else 0 := by
  set K : ℝ := (Fintype.card I : ℝ)
  have hK : 0 < K := by simp only [K]; exact_mod_cast Fintype.card_pos
  have h1 : ∀ t : ℕ, K ^ 2 * (Real.log ((t + 1 : ℕ) + K) - Real.log ((t : ℕ) + K)) - K / (B + 1) ≤
      ∑ j : I, ∑ m ∈ Finset.range B, if n t j < m + 1 then 1 / ((m : ℝ) + 1) ^ 2 else 0 := by
    intro t
    have ht : (0 : ℝ) < t + K := by positivity
    have h2 : ∀ x : ℝ, 0 < x → 2 * (K / (t + K)) - x * (K / (t + K)) ^ 2 ≤ 1 / x := by
      intro x hx; rw [le_div_iff₀ hx]; nlinarith [sq_nonneg (x * (K / (t + K)) - 1)]
    have h3 : K ^ 2 / (t + K) ≤ ∑ j : I, 1 / ((n t j : ℝ) + 1) := by
      calc K ^ 2 / (t + K) = ∑ j : I, (2 * (K / (t + K)) - ((n t j : ℝ) + 1) * (K / (t + K)) ^ 2) := by
            rw [Finset.sum_sub_distrib, ← Finset.sum_mul _ (fun j => (n t j : ℝ) + 1), Finset.sum_add_distrib, ← Nat.cast_sum, hn]
            simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
            change _ = K * _ - ((t : ℝ) + K) * _
            field_simp; ring
        _ ≤ _ := Finset.sum_le_sum fun j _ => h2 _ (by positivity)
    have h4 : Real.log ((t + 1 : ℕ) + K) - Real.log ((t : ℕ) + K) ≤ 1 / (t + K) := by
      push_cast
      rw [← Real.log_div (by positivity) ht.ne']
      refine (Real.log_le_sub_one_of_pos (by positivity)).trans (le_of_eq ?_)
      field_simp; ring
    calc _ ≤ K ^ 2 / (t + K) - K / (B + 1) := by
          have := mul_le_mul_of_nonneg_left h4 (sq_nonneg K); rw [mul_one_div] at this; linarith
      _ ≤ ∑ j : I, (1 / ((n t j : ℝ) + 1) - 1 / ((B : ℝ) + 1)) := by
          rw [Finset.sum_sub_distrib]; simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
          change _ ≤ _ - K * _
          rw [mul_one_div]; linarith
      _ ≤ _ := Finset.sum_le_sum fun j _ => inv_sq_tail _ _
  have h5 := Finset.sum_le_sum fun t (_ : t ∈ Finset.range (Fintype.card I * B)) => h1 t
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_range_sub (fun t : ℕ => Real.log ((t : ℕ) + K))] at h5
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul, Nat.cast_mul, Nat.cast_zero, zero_add] at h5
  have h6 : Real.log (K * B + K) - Real.log K = Real.log (B + 1) := by
    rw [← Real.log_div (by positivity) hK.ne']; congr 1; field_simp
  have h7 : K * B * (K / (B + 1)) ≤ K ^ 2 := by
    rw [mul_div_assoc', div_le_iff₀ (by positivity)]; nlinarith [sq_nonneg K]
  change K ^ 2 * (Real.log (K * B + K) - Real.log K) - K * B * (K / (B + 1)) ≤ _ at h5
  rw [h6] at h5
  calc _ ≤ _ := (by linarith : _ ≤ K ^ 2 * Real.log (B + 1) - K * B * (K / (B + 1)))
    _ ≤ _ := h5
    _ = _ := by
      rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun j _ => ?_
      rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun m _ => ?_
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs <;> simp

variable [MeasurableSpace I] [MeasurableSingletonClass I]

/-- No agent whose look-ahead `h` is fixed in advance has a factor below the number of skills `K`, even if it draws lots `s`, knows the number of episodes `N`, and all courses are
certain, unrelated and never rise. For every `ρ < K` there is an `N` such that every agent that sees only the losses of the next `h + 1` practices of each skill meets a skill `j`,
free after `M` practices, for which it loses more than `ρ M` in `N` episodes. Practising `j` alone loses at most `M`. `N` depends on `h`: a look-ahead that grows with `N` is not excluded. -/
theorem forecast_needed [Nonempty I] (h : ℕ) {ρ : ℝ} (h0 : 0 ≤ ρ) (hρ : ρ < Fintype.card I) :
    ∃ N : ℕ, ∀ {S : Type*} [MeasurableSpace S] {ν : Measure S} [IsProbabilityMeasure ν]
      (R : S → List (I → Fin (h + 1) → ℝ) → I) (_ : ∀ H, Measurable fun s => R s H),
    ∃ (j : I) (M : ℕ), 0 < M ∧ ∑ t ∈ Finset.range N, ripe j M j t ≤ M ∧
      ENNReal.ofReal (ρ * M) < ∫⁻ s, ENNReal.ofReal (lookLoss h (ripe j M) (R s) N) ∂ν := by
  set K : ℝ := (Fintype.card I : ℝ)
  have hK : 0 < K := by simp only [K]; exact_mod_cast Fintype.card_pos
  obtain ⟨B, hB⟩ := exists_nat_gt (Real.exp ((K + ρ * (1 + 2 * h)) / (K - ρ)))
  have hlog : (K + ρ * (1 + 2 * h)) / (K - ρ) < Real.log (B + 1) := by
    rw [Real.lt_log_iff_exp_lt (by positivity)]; linarith
  rw [div_lt_iff₀ (by linarith)] at hlog
  refine ⟨Fintype.card I * B, fun {S} _ {ν} _ R hR => ?_⟩
  by_contra hcon
  push Not at hcon
  set c : S → ℕ → I → ℕ := fun s t => (look h (fun _ _ => 1) (R s) t).1 with hc
  have hcm : ∀ t j, Measurable fun s => c s t j := by
    have h1 : ∀ t s, (look h (fun _ _ => 1) (R s) t).2 = List.replicate t fun _ _ => 1 := by
      intro t s; induction t with
      | zero => rfl
      | succ t ih => simp only [look, ih, List.replicate_succ]
    intro t j
    induction t with
    | zero => exact measurable_const
    | succ t ih =>
      have h2 : (fun s => c s (t + 1) j) = fun s => c s t j + if R s (List.replicate (t + 1) fun _ _ => 1) = j then 1 else 0 := by
        funext s; simp only [hc, look_step, pick, h1]
      rw [h2]; exact ih.add (Measurable.ite (hR _ (measurableSet_singleton j)) measurable_const measurable_const)
  set X : I → ℕ → S → ℝ := fun j m s => ∑ t ∈ Finset.range (Fintype.card I * B), if c s t j < m + 1 then (1 : ℝ) else 0
  have hXm : ∀ j m, Measurable (X j m) := fun j m => Finset.measurable_sum _ fun t _ =>
    Measurable.ite (measurableSet_lt (hcm t j) measurable_const) measurable_const measurable_const
  have hX0 : ∀ j m s, 0 ≤ X j m s := fun j m s => Finset.sum_nonneg fun t _ => by split_ifs <;> norm_num
  have hX : ∀ j m, ∫⁻ s, ENNReal.ofReal (X j m s) ∂ν ≤ ENNReal.ofReal (ρ * (m + 1 + h)) := by
    intro j m
    refine (lintegral_mono fun s => ENNReal.ofReal_le_ofReal (loss_ge (R := R s) (h := h) (j := j) (m + 1) _)).trans ?_
    simpa using hcon j (m + 1 + h) (by omega) (known_loss _)
  have h1 : ENNReal.ofReal (K ^ 2 * (Real.log (B + 1) - 1)) ≤
      ENNReal.ofReal (∑ _j : I, ∑ m ∈ Finset.range B, 1 / ((m : ℝ) + 1) ^ 2 * (ρ * (m + 1 + h))) := by
    calc _ = ∫⁻ _, ENNReal.ofReal (K ^ 2 * (Real.log (B + 1) - 1)) ∂ν := by simp
      _ ≤ ∫⁻ s, ENNReal.ofReal (∑ j : I, ∑ m ∈ Finset.range B, 1 / ((m : ℝ) + 1) ^ 2 * X j m s) ∂ν :=
          lintegral_mono fun s => ENNReal.ofReal_le_ofReal (spread (c s) (fun t => look_sum t) B)
      _ = ∑ j : I, ∑ m ∈ Finset.range B, ENNReal.ofReal (1 / ((m : ℝ) + 1) ^ 2) * ∫⁻ s, ENNReal.ofReal (X j m s) ∂ν := by
          have h2 : ∀ s, ENNReal.ofReal (∑ j : I, ∑ m ∈ Finset.range B, 1 / ((m : ℝ) + 1) ^ 2 * X j m s) =
              ∑ j : I, ∑ m ∈ Finset.range B, ENNReal.ofReal (1 / ((m : ℝ) + 1) ^ 2) * ENNReal.ofReal (X j m s) := by
            intro s
            rw [ENNReal.ofReal_sum_of_nonneg fun j _ => Finset.sum_nonneg fun m _ => mul_nonneg (by positivity) (hX0 _ _ _)]
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [ENNReal.ofReal_sum_of_nonneg fun m _ => mul_nonneg (by positivity) (hX0 _ _ _)]
            exact Finset.sum_congr rfl fun m _ => ENNReal.ofReal_mul (by positivity)
          simp_rw [h2]
          rw [lintegral_finsetSum _ fun j _ => Finset.measurable_sum _ fun m _ => (hXm j m).ennreal_ofReal.const_mul _]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [lintegral_finsetSum _ fun m _ => (hXm j m).ennreal_ofReal.const_mul _]
          exact Finset.sum_congr rfl fun m _ => lintegral_const_mul _ (hXm j m).ennreal_ofReal
      _ ≤ ∑ j : I, ∑ m ∈ Finset.range B, ENNReal.ofReal (1 / ((m : ℝ) + 1) ^ 2) * ENNReal.ofReal (ρ * (m + 1 + h)) := by
          gcongr with j _ m _; exact hX j m
      _ = _ := by
          rw [ENNReal.ofReal_sum_of_nonneg fun j _ => Finset.sum_nonneg fun m _ => by positivity]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [ENNReal.ofReal_sum_of_nonneg fun m _ => by positivity]
          exact Finset.sum_congr rfl fun m _ => (ENNReal.ofReal_mul (by positivity)).symm
  have h3 : ∀ B : ℕ, ∑ m ∈ Finset.range (B + 1), 1 / ((m : ℝ) + 1) ^ 2 * (ρ * (m + 1 + h)) ≤ ρ * (1 + Real.log (B + 1) + h * (2 - 1 / (B + 1))) := by
    intro B
    induction B with
    | zero => simp; nlinarith
    | succ B ih =>
      rw [Finset.sum_range_succ]; push_cast
      have h4 : 1 / ((B : ℝ) + 1 + 1) ≤ Real.log (B + 1 + 1) - Real.log (B + 1) := by
        have := Real.log_le_sub_one_of_pos (by positivity : (0 : ℝ) < (B + 1) / (B + 1 + 1))
        rw [Real.log_div (by positivity) (by positivity)] at this
        have h5 : ((B : ℝ) + 1) / (B + 1 + 1) - 1 = - (1 / (B + 1 + 1)) := by field_simp; ring
        linarith
      have h5 : 1 / ((B : ℝ) + 1 + 1) ^ 2 ≤ 1 / (B + 1) - 1 / (B + 1 + 1) := by
        rw [div_sub_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith [B.cast_nonneg (α := ℝ)]
      have h6 : 1 / ((B : ℝ) + 1 + 1) ^ 2 * (ρ * (B + 1 + 1 + h)) = ρ * (1 / (B + 1 + 1) + h * (1 / (B + 1 + 1) ^ 2)) := by
        field_simp
      have h7 := mul_le_mul_of_nonneg_left h5 (h.cast_nonneg (α := ℝ))
      have h8 := mul_le_mul_of_nonneg_left (add_le_add h4 h7) h0
      rw [h6]; nlinarith
  have h4 : 0 ≤ K * (ρ * (1 + Real.log (B + 1) + 2 * h)) := by have := Real.log_nonneg (by linarith [B.cast_nonneg (α := ℝ)] : (1 : ℝ) ≤ B + 1); positivity
  have h5 : K ^ 2 * (Real.log (B + 1) - 1) ≤ K * (ρ * (1 + Real.log (B + 1) + 2 * h)) := by
    have h6 := (ENNReal.ofReal_le_ofReal_iff (Finset.sum_nonneg fun j _ => Finset.sum_nonneg fun m _ => by positivity)).1 h1
    refine h6.trans ?_
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    refine mul_le_mul_of_nonneg_left (((Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono B.le_succ) fun m _ _ => by positivity).trans
      (h3 B)).trans (mul_le_mul_of_nonneg_left ?_ h0)) hK.le
    have : (0 : ℝ) ≤ h * (1 / (B + 1)) := by positivity
    linarith
  have h7 : K * (Real.log (B + 1) - 1) ≤ ρ * (1 + Real.log (B + 1) + 2 * h) := by
    refine le_of_mul_le_mul_left ?_ hK; linarith [h5, (by ring : K * (K * (Real.log (B + 1) - 1)) = K ^ 2 * (Real.log (B + 1) - 1))]
  nlinarith

end Forecast


/-! ### One skill: the price of a stretch of practice -/

/-- One skill. `law`: prior over its course. Practice number `k` shows `out k` and loses `loss k`; both may depend on `k` in any way. -/
structure Skill (E O : Type*) [MeasurableSpace E] [MeasurableSpace O] (B : ℝ) where
  law : Measure E
  prob : IsProbabilityMeasure law
  out : ℕ → E → O
  loss : ℕ → E → ℝ
  out_meas : ∀ k, Measurable (out k)
  loss_meas : ∀ k, Measurable (loss k)
  loss_nonneg : ∀ k e, 0 ≤ loss k e
  loss_le : ∀ k e, loss k e ≤ B

/-- Measurable and bounded. -/
def Nice {E : Type*} [MeasurableSpace E] (f : E → ℝ) : Prop := Measurable f ∧ ∃ C, ∀ e, |f e| ≤ C

namespace Nice
variable {E : Type*} [MeasurableSpace E] {f g : E → ℝ}
lemma const (c : ℝ) : Nice fun _ : E => c := ⟨measurable_const, |c|, fun _ => le_rfl⟩
lemma add (hf : Nice f) (hg : Nice g) : Nice fun e => f e + g e := by
  obtain ⟨h1, C, h2⟩ := hf; obtain ⟨h3, D, h4⟩ := hg
  exact ⟨h1.add h3, C + D, fun e => (abs_add_le _ _).trans (add_le_add (h2 e) (h4 e))⟩
lemma neg (hf : Nice f) : Nice fun e => - f e := by
  obtain ⟨h1, C, h2⟩ := hf; exact ⟨h1.neg, C, fun e => by rw [abs_neg]; exact h2 e⟩
lemma sub (hf : Nice f) (hg : Nice g) : Nice fun e => f e - g e := by simpa only [sub_eq_add_neg] using hf.add hg.neg
lemma smul (hf : Nice f) (c : ℝ) : Nice fun e => c * f e := by
  obtain ⟨h1, C, h2⟩ := hf
  exact ⟨h1.const_mul c, |c| * C, fun e => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (h2 e) (abs_nonneg c)⟩
lemma sum {J : Type*} {s : Finset J} {f : J → E → ℝ} (hf : ∀ j ∈ s, Nice (f j)) : Nice fun e => ∑ j ∈ s, f j e := by
  induction s using Finset.induction_on with
  | empty => simpa using const (E := E) 0
  | insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact (hf a (Finset.mem_insert_self _ _)).add (ih fun j hj => hf j (Finset.mem_insert_of_mem hj))
lemma int {ν : Measure E} [IsFiniteMeasure ν] (hf : Nice f) : Integrable f ν := by
  obtain ⟨h1, C, h2⟩ := hf
  exact Integrable.of_bound h1.aestronglyMeasurable C (ae_of_all _ h2)
end Nice

namespace Skill
variable {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} (A : Skill E O B)
instance : IsProbabilityMeasure A.law := A.prob

/-- The courses that show the outcomes `h`, newest first. -/
def at_ : List O → Set E
  | [] => Set.univ
  | o :: h => at_ h ∩ {e | A.out h.length e = o}

/-- The belief's mean of `f` after the outcomes `h` (0 after outcomes of chance 0). -/
noncomputable def avg (h : List O) (f : E → ℝ) : ℝ := (A.law.real (A.at_ h))⁻¹ * ∫ e in A.at_ h, f e ∂A.law

/-- One more practice at the price `x` per practice, then `φ` of what is known. -/
noncomputable def next (β : ℝ) (φ : List O → ℝ) (x : ℝ) (h : List O) : ℝ :=
  A.avg h fun e => A.loss h.length e - x + β * φ (A.out h.length e :: h)

/-- Least expected (loss − `x` per practice), discounted, over all ways to stop within `n` practices. -/
noncomputable def least (β : ℝ) : ℕ → ℝ → List O → ℝ
  | 0, _, _ => 0
  | n + 1, x, h => min 0 (A.next β (least β n x) x h)

/-- The same without a limit on the length of the stretch. -/
noncomputable def debt (β x : ℝ) (h : List O) : ℝ := ⨅ n, A.least β n x h

/-- The price of the skill: the largest loss per practice at which no stretch of practice is worth starting. `price_mul_le`, `price_tight`: it is
the least (expected loss) / (expected length) over all stretches, both discounted, where a stretch may stop on what it sees. -/
noncomputable def price (β : ℝ) (h : List O) : ℝ := sSup {x | 0 ≤ x ∧ x ≤ B ∧ A.debt β x h = 0}

variable {A} {β : ℝ}

lemma avg_mul (h : List O) (f : E → ℝ) : A.law.real (A.at_ h) * A.avg h f = ∫ e in A.at_ h, f e ∂A.law := by
  rw [avg]
  by_cases h0 : A.law.real (A.at_ h) = 0
  · rw [h0, zero_mul, setIntegral_measure_zero _ ((measureReal_eq_zero_iff).1 h0)]
  · rw [mul_inv_cancel_left₀ h0]

lemma avg_const {c : ℝ} (hc : 0 ≤ c) (h : List O) : A.avg h (fun _ => c) ≤ c ∧ 0 ≤ A.avg h fun _ => c := by
  rw [avg, setIntegral_const, smul_eq_mul]
  by_cases h0 : A.law.real (A.at_ h) = 0
  · simp [h0, hc]
  · rw [inv_mul_cancel_left₀ h0]; exact ⟨le_rfl, hc⟩

lemma avg_le {f g : E → ℝ} (hf : Nice f) (hg : Nice g) {c : ℝ} (hc : 0 ≤ c) (h1 : ∀ e, f e ≤ g e + c) (h : List O) : A.avg h f ≤ A.avg h g + c := by
  calc A.avg h f ≤ A.avg h fun e => g e + c := by
        refine mul_le_mul_of_nonneg_left (integral_mono hf.int (hg.add (Nice.const c)).int h1) (inv_nonneg.2 measureReal_nonneg)
    _ = A.avg h g + A.avg h fun _ => c := by
        rw [avg, integral_add hg.int (Nice.const c).int, mul_add]; rfl
    _ ≤ _ := by linarith [(avg_const (A := A) hc h).1]

variable [MeasurableSingletonClass O] [Countable O]

lemma at_meas (h : List O) : MeasurableSet (A.at_ h) := by
  induction h with
  | nil => exact MeasurableSet.univ
  | cons o h ih => exact ih.inter (A.out_meas _ (measurableSet_singleton o))

lemma nice_step {φ : List O → ℝ} {C : ℝ} (hφ : ∀ h, |φ h| ≤ C) (x : ℝ) (h : List O) :
    Nice fun e => A.loss h.length e - x + β * φ (A.out h.length e :: h) := by
  refine (Nice.sub ⟨A.loss_meas _, B, fun e => ?_⟩ (Nice.const x)).add (Nice.smul ⟨?_, C, fun e => hφ _⟩ β)
  · rw [abs_of_nonneg (A.loss_nonneg _ e)]; exact A.loss_le _ e
  · exact (measurable_of_countable fun o => φ (o :: h)).comp (A.out_meas _)

lemma next_le (hβ : 0 ≤ β) {φ ψ : List O → ℝ} {C D c d x x' : ℝ} (hφ : ∀ h, |φ h| ≤ C) (hψ : ∀ h, |ψ h| ≤ D) (hd : 0 ≤ d)
    (h1 : ∀ h, φ h ≤ ψ h + c) (h2 : x' - x + β * c ≤ d) (h : List O) : A.next β φ x h ≤ A.next β ψ x' h + d :=
  avg_le (nice_step hφ x h) (nice_step hψ x' h) hd (fun e => by
    have := mul_le_mul_of_nonneg_left (h1 (A.out h.length e :: h)) hβ; linarith) h

section
variable (h0 : 0 ≤ β) (h1 : β < 1)
include h0 h1

lemma least_bound {x : ℝ} (hx : 0 ≤ x) (n : ℕ) (h : List O) : -(x / (1 - β)) ≤ A.least β n x h ∧ A.least β n x h ≤ 0 := by
  have hb : 0 < 1 - β := by linarith
  induction n generalizing h with
  | zero => exact ⟨neg_nonpos.2 (div_nonneg hx hb.le), le_rfl⟩
  | succ n ih =>
    refine ⟨le_min (neg_nonpos.2 (div_nonneg hx hb.le)) ?_, min_le_left _ _⟩
    have h2 : 0 ≤ x / (1 - β) := div_nonneg hx hb.le
    have h3 : A.avg h (fun _ => 0) ≤ A.next β (A.least β n x) x h + x / (1 - β) :=
      avg_le (Nice.const 0) (nice_step (C := x / (1 - β)) (fun h => abs_le.2 ⟨(ih h).1, (ih h).2.trans h2⟩) x h) h2 (fun e => by
        have h4 := mul_le_mul_of_nonneg_left (ih (A.out h.length e :: h)).1 h0
        have h5 : x + β * (x / (1 - β)) = x / (1 - β) := by field_simp; ring
        linarith [A.loss_nonneg h.length e]) h
    linarith [(avg_const (A := A) le_rfl h).2]

lemma least_abs {x : ℝ} (hx : 0 ≤ x) (n : ℕ) (h : List O) : |A.least β n x h| ≤ x / (1 - β) :=
  abs_le.2 ⟨(least_bound h0 h1 hx n h).1, (least_bound h0 h1 hx n h).2.trans (div_nonneg hx (by linarith))⟩

lemma least_succ {x : ℝ} (hx : 0 ≤ x) (n : ℕ) (h : List O) : A.least β (n + 1) x h ≤ A.least β n x h := by
  induction n generalizing h with
  | zero => exact min_le_left _ _
  | succ n ih =>
    refine min_le_min le_rfl ?_
    simpa using next_le (A := A) h0 (least_abs h0 h1 hx (n + 1)) (least_abs h0 h1 hx n) le_rfl (c := 0) (x := x) (x' := x) (fun h => by simpa using ih h) (by simp) h

lemma least_lip {x x' : ℝ} (hx : 0 ≤ x) (hxx : x ≤ x') (n : ℕ) (h : List O) :
    A.least β n x' h ≤ A.least β n x h ∧ A.least β n x h ≤ A.least β n x' h + (x' - x) / (1 - β) := by
  have hb : 0 < 1 - β := by linarith
  have hd : 0 ≤ (x' - x) / (1 - β) := div_nonneg (by linarith) hb.le
  have he : x' - x + β * ((x' - x) / (1 - β)) = (x' - x) / (1 - β) := by field_simp; ring
  induction n generalizing h with
  | zero => exact ⟨le_rfl, by simpa [least] using hd⟩
  | succ n ih =>
    have h2 := next_le (A := A) h0 (least_abs h0 h1 (hx.trans hxx) n) (least_abs h0 h1 hx n) le_rfl (c := 0) (x := x') (x' := x) (fun h => by simpa using (ih h).1) (by linarith) h
    have h3 := next_le (A := A) h0 (least_abs h0 h1 hx n) (least_abs h0 h1 (hx.trans hxx) n) hd (x := x) (x' := x') (fun h => (ih h).2) he.le h
    refine ⟨min_le_min le_rfl (by simpa using h2), ?_⟩
    rw [least, least, ← min_add_add_right]
    exact min_le_min (by linarith) h3

lemma least_lim {x : ℝ} (hx : 0 ≤ x) (h : List O) : Tendsto (fun n => A.least β n x h) atTop (𝓝 (A.debt β x h)) :=
  tendsto_atTop_ciInf (antitone_nat_of_succ_le fun n => least_succ h0 h1 hx n h) ⟨-(x / (1 - β)), by rintro _ ⟨n, rfl⟩; exact (least_bound h0 h1 hx n h).1⟩

lemma debt_bound {x : ℝ} (hx : 0 ≤ x) (h : List O) : -(x / (1 - β)) ≤ A.debt β x h ∧ A.debt β x h ≤ 0 :=
  ⟨ge_of_tendsto' (least_lim h0 h1 hx h) fun n => (least_bound h0 h1 hx n h).1, le_of_tendsto' (least_lim h0 h1 hx h) fun n => (least_bound h0 h1 hx n h).2⟩

lemma debt_abs {x : ℝ} (hx : 0 ≤ x) (h : List O) : |A.debt β x h| ≤ x / (1 - β) :=
  abs_le.2 ⟨(debt_bound h0 h1 hx h).1, (debt_bound h0 h1 hx h).2.trans (div_nonneg hx (by linarith))⟩

lemma debt_lip {x x' : ℝ} (hx : 0 ≤ x) (hxx : x ≤ x') (h : List O) :
    A.debt β x' h ≤ A.debt β x h ∧ A.debt β x h ≤ A.debt β x' h + (x' - x) / (1 - β) :=
  ⟨le_of_tendsto_of_tendsto' (least_lim h0 h1 (hx.trans hxx) h) (least_lim h0 h1 hx h) fun n => (least_lip h0 h1 hx hxx n h).1,
    le_of_tendsto_of_tendsto' (least_lim h0 h1 hx h) ((least_lim h0 h1 (hx.trans hxx) h).add_const _) fun n => (least_lip h0 h1 hx hxx n h).2⟩

/-- Stop now, or practise once more and go on in the best way. -/
lemma debt_eq {x : ℝ} (hx : 0 ≤ x) (h : List O) : A.debt β x h = min 0 (A.next β (A.debt β x) x h) := by
  have h2 : Tendsto (fun n => A.next β (A.least β n x) x h) atTop (𝓝 (A.next β (A.debt β x) x h)) := by
    refine Tendsto.const_mul _ (tendsto_integral_of_dominated_convergence (fun _ => B + x + β * (x / (1 - β))) (fun n => ?_) (integrable_const _) (fun n => ?_) ?_)
    · exact (nice_step (least_abs h0 h1 hx n) x h).1.aestronglyMeasurable
    · refine ae_of_all _ fun e => ?_
      have h3 := A.loss_nonneg h.length e; have h4 := A.loss_le h.length e
      have h5 := abs_le.1 (least_abs (A := A) h0 h1 hx n (A.out h.length e :: h))
      rw [Real.norm_eq_abs, abs_le]
      constructor <;> nlinarith [mul_le_mul_of_nonneg_left h5.1 h0, mul_le_mul_of_nonneg_left h5.2 h0]
    · exact ae_of_all _ fun e => ((least_lim h0 h1 hx _).const_mul β).const_add _
  exact tendsto_nhds_unique ((tendsto_add_atTop_iff_nat 1).2 (least_lim h0 h1 hx h)) (tendsto_const_nhds.min h2)

lemma next_lip {x x' : ℝ} (hx : 0 ≤ x) (hxx : x ≤ x') (h : List O) :
    A.next β (A.debt β x) x h ≤ A.next β (A.debt β x') x' h + (x' - x) / (1 - β) := by
  have hb : 0 < 1 - β := by linarith
  have he : x' - x + β * ((x' - x) / (1 - β)) = (x' - x) / (1 - β) := by field_simp; ring
  exact next_le h0 (debt_abs h0 h1 hx) (debt_abs h0 h1 (hx.trans hxx)) (div_nonneg (by linarith) hb.le) (fun h => (debt_lip h0 h1 hx hxx h).2) he.le h

lemma debt_zero (h : List O) : A.debt β 0 h = 0 := by
  have := debt_bound (A := A) h0 h1 le_rfl h; simp at this; linarith

variable (hB : 0 ≤ B)
include hB

lemma price_mem (h : List O) : 0 ≤ A.price β h ∧ A.price β h ≤ B :=
  ⟨le_csSup ⟨B, fun _ hx => hx.2.1⟩ ⟨le_rfl, hB, debt_zero h0 h1 h⟩, csSup_le ⟨0, le_rfl, hB, debt_zero h0 h1 h⟩ fun _ hx => hx.2.1⟩

/-- At or below its price nothing is gained by practising the skill. -/
lemma debt_below {x : ℝ} (hx : 0 ≤ x) {h : List O} (hxp : x ≤ A.price β h) : A.debt β x h = 0 := by
  have hb : 0 < 1 - β := by linarith
  refine le_antisymm (debt_bound h0 h1 hx h).2 (le_of_forall_pos_le_add fun ε hε => ?_)
  obtain ⟨z, ⟨hz0, hzB, hz⟩, h2⟩ := exists_lt_of_lt_csSup (s := {x | 0 ≤ x ∧ x ≤ B ∧ A.debt β x h = 0}) ⟨0, le_rfl, hB, debt_zero h0 h1 h⟩
    (lt_of_lt_of_le (sub_lt_self x (mul_pos hε hb)) hxp)
  rcases le_total x z with h3 | h3
  · linarith [(debt_lip (A := A) h0 h1 hx h3 h).1]
  · have h4 := (debt_lip (A := A) h0 h1 hz0 h3 h).2
    have h5 : (x - z) / (1 - β) ≤ ε := by rw [div_le_iff₀ hb]; linarith
    linarith

/-- At or above its price, going on is a best choice. -/
lemma next_above {x : ℝ} (hxB : x ≤ B) {h : List O} (hxp : A.price β h ≤ x) :
    A.next β (A.debt β x) x h = A.debt β x h ∧ (x = A.price β h → A.debt β x h = 0) := by
  have hb : 0 < 1 - β := by linarith
  have hx : 0 ≤ x := (price_mem h0 h1 hB h).1.trans hxp
  have key : A.next β (A.debt β x) x h ≤ 0 := by
    by_contra h2
    push Not at h2
    have hB0 : A.next β (A.debt β B) B h ≤ 0 := by
      have h3 := next_le (A := A) h0 (φ := A.debt β B) (ψ := fun _ => 0) (C := B / (1 - β)) (D := 0) (c := 0) (d := 0) (x := B) (x' := B)
        (debt_abs h0 h1 hB) (by simp) le_rfl (fun h => by simpa using (debt_bound h0 h1 hB h).2) (by simp) h
      have h4 : A.next β (fun _ => 0) B h ≤ 0 := by
        have := avg_le (A := A) (nice_step (A := A) (β := β) (φ := fun _ => 0) (C := 0) (by simp) B h) (Nice.const 0) le_rfl
          (fun e => by simpa using A.loss_le h.length e) h
        have h5 := (avg_const (A := A) le_rfl h).1
        rw [next]; linarith
      linarith
    have hlt : x < B := lt_of_le_of_ne hxB fun h3 => by subst h3; linarith
    set z := min B (x + (1 - β) * A.next β (A.debt β x) x h) with hz
    have hxz : x < z := lt_min hlt (by nlinarith)
    have h3 := next_lip (A := A) h0 h1 hx hxz.le h
    have h4 : (z - x) / (1 - β) ≤ A.next β (A.debt β x) x h := by rw [div_le_iff₀ hb]; linarith [min_le_right B (x + (1 - β) * A.next β (A.debt β x) x h)]
    have h5 : A.debt β z h = 0 := by rw [debt_eq h0 h1 (hx.trans hxz.le)]; exact min_eq_left (by linarith)
    have h6 : z ≤ A.price β h := le_csSup ⟨B, fun _ hx => hx.2.1⟩ ⟨hx.trans hxz.le, min_le_left _ _, h5⟩
    linarith
  exact ⟨by rw [debt_eq h0 h1 hx, min_eq_right key], fun h2 => debt_below h0 h1 hB hx h2.le⟩

end

/-- Expected discounted total of `f` over a stretch of at most `n` practices from `h`. The first is always taken; `S m h'` says whether to go on
when `h'` is known and `m` more are allowed. -/
noncomputable def stretch (A : Skill E O B) (β : ℝ) (f : ℕ → E → ℝ) (S : ℕ → List O → Prop) : ℕ → List O → ℝ
  | 0, _ => 0
  | n + 1, h => A.avg h fun e => f h.length e + β * (if S n (A.out h.length e :: h) then stretch A β f S n (A.out h.length e :: h) else 0)

section
variable {f : ℕ → E → ℝ} {S : ℕ → List O → Prop} {F x : ℝ}

lemma stretch_bound (h0 : 0 ≤ β) (hF : 0 ≤ F) (hfm : ∀ k, Measurable (f k)) (hf : ∀ k e, |f k e| ≤ F) :
    ∀ n, ∃ C, 0 ≤ C ∧ ∀ h, |stretch A β f S n h| ≤ C
  | 0 => ⟨0, le_rfl, fun h => by simp [stretch]⟩
  | n + 1 => by
    obtain ⟨C, hC, h1⟩ := stretch_bound h0 hF hfm hf n
    have h2 : ∀ (h : List O) e, |f h.length e + β * (if S n (A.out h.length e :: h) then stretch A β f S n (A.out h.length e :: h) else 0)| ≤ F + β * C := by
      intro h e
      refine (abs_add_le _ _).trans (add_le_add (hf _ _) ?_)
      rw [abs_mul, abs_of_nonneg h0]; refine mul_le_mul_of_nonneg_left ?_ h0
      split_ifs; · exact h1 _
      · simpa using hC
    have hC' : 0 ≤ F + β * C := by positivity
    refine ⟨F + β * C, hC', fun h => ?_⟩
    have hn : Nice fun e => f h.length e + β * (if S n (A.out h.length e :: h) then stretch A β f S n (A.out h.length e :: h) else 0) :=
      ⟨(hfm _).add (((measurable_of_countable fun o => if S n (o :: h) then stretch A β f S n (o :: h) else 0).comp (A.out_meas _)).const_mul β), _, h2 h⟩
    have h3 := avg_le (A := A) hn (Nice.const 0) hC' (fun e => by simpa using (abs_le.1 (h2 h e)).2) h
    have h4 := avg_le (A := A) (Nice.const 0) hn hC' (fun e => by linarith [(abs_le.1 (h2 h e)).1]) h
    have h5 := avg_const (A := A) le_rfl h
    rw [abs_le, stretch]; constructor <;> linarith [h5.1, h5.2]

lemma stretch_nice (h0 : 0 ≤ β) (hF : 0 ≤ F) (hfm : ∀ k, Measurable (f k)) (hf : ∀ k e, |f k e| ≤ F) (n : ℕ) (h : List O) :
    Nice fun e => f h.length e + β * (if S n (A.out h.length e :: h) then stretch A β f S n (A.out h.length e :: h) else 0) := by
  obtain ⟨C, hC, h1⟩ := stretch_bound (A := A) (S := S) h0 hF hfm hf n
  refine Nice.add ⟨hfm _, F, hf _⟩ (Nice.smul ⟨(measurable_of_countable fun o => if S n (o :: h) then stretch A β f S n (o :: h) else 0).comp
    (A.out_meas _), C, fun e => ?_⟩ β)
  simp only [Function.comp]
  split_ifs; · exact h1 _
  · simpa using hC

/-- Loss minus `x` per practice, in one recursion. -/
lemma stretch_sub (h0 : 0 ≤ β) (hB : 0 ≤ B) (n : ℕ) (h : List O) :
    stretch A β A.loss S (n + 1) h - x * stretch A β (fun _ _ => 1) S (n + 1) h = A.next β
      (fun h' => if S n h' then stretch A β A.loss S n h' - x * stretch A β (fun _ _ => 1) S n h' else 0) x h := by
  have h1 := stretch_nice (A := A) (S := S) h0 hB A.loss_meas (fun k e => by rw [abs_of_nonneg (A.loss_nonneg k e)]; exact A.loss_le k e) n h
  have h2 := stretch_nice (A := A) (S := S) (f := fun _ _ => 1) h0 zero_le_one (fun _ => measurable_const) (fun _ _ => by simp) n h
  rw [stretch, stretch, next, avg, avg, avg, mul_left_comm, ← mul_sub, ← integral_const_mul, ← integral_sub h1.int (h2.smul x).int]
  congr 1; refine integral_congr_ae (ae_of_all _ fun e => ?_)
  dsimp only; split_ifs <;> ring

lemma least_le_stretch (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (hx : 0 ≤ x) : ∀ n h,
    A.least β n x h ≤ stretch A β A.loss S n h - x * stretch A β (fun _ _ => 1) S n h
  | 0, h => by simp [least, stretch]
  | n + 1, h => by
    rw [stretch_sub h0 hB]
    obtain ⟨C, hC, h2⟩ := stretch_bound (A := A) (S := S) h0 hB A.loss_meas (fun k e => by rw [abs_of_nonneg (A.loss_nonneg k e)]; exact A.loss_le k e) n
    obtain ⟨D, hD, h3⟩ := stretch_bound (A := A) (S := S) (f := fun _ _ => 1) h0 zero_le_one (fun _ => measurable_const) (fun _ _ => by simp) n
    refine (min_le_right _ _).trans ?_
    simpa using next_le (A := A) h0 (c := 0) (x := x) (x' := x) (D := C + x * D) (least_abs h0 h1 hx n) (fun h' => by
      split_ifs
      · refine (abs_sub _ _).trans (add_le_add (h2 h') ?_)
        rw [abs_mul, abs_of_nonneg hx]; exact mul_le_mul_of_nonneg_left (h3 h') hx
      · simp; positivity) le_rfl (fun h' => by
      split_ifs
      · simpa using least_le_stretch h0 h1 hB hx n h'
      · simpa using (least_bound h0 h1 hx n h').2) (by simp) h

/-- No stretch of practice, whatever it stops on, costs less per practice than the price. -/
theorem price_mul_le (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (S : ℕ → List O → Prop) (n : ℕ) (h : List O) :
    A.price β h * stretch A β (fun _ _ => 1) S n h ≤ stretch A β A.loss S n h := by
  have hp := (price_mem (A := A) h0 h1 hB h).1
  have h2 := debt_below (A := A) h0 h1 hB hp le_rfl
  have h3 : A.debt β (A.price β h) h ≤ A.least β n (A.price β h) h :=
    ciInf_le ⟨-(A.price β h / (1 - β)), by rintro _ ⟨n, rfl⟩; exact (least_bound h0 h1 hp n h).1⟩ n
  linarith [least_le_stretch (A := A) (S := S) h0 h1 hB hp n h]

/-- Some stretch comes as close to the price as wanted. -/
theorem price_tight (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {h : List O} (hx : A.price β h < x) (hxB : x ≤ B) :
    ∃ S n, stretch A β A.loss S (n + 1) h < x * stretch A β (fun _ _ => 1) S (n + 1) h := by
  have hx0 : 0 ≤ x := (price_mem (A := A) h0 h1 hB h).1.trans hx.le
  have key : ∀ n h, A.next β (A.least β n x) x h = stretch A β A.loss (fun m h' => A.least β m x h' < 0) (n + 1) h -
      x * stretch A β (fun _ _ => 1) (fun m h' => A.least β m x h' < 0) (n + 1) h := by
    intro n
    induction n with
    | zero => intro h; rw [stretch_sub h0 hB]; congr 1; funext h'; simp [least]
    | succ n ih =>
      intro h; rw [stretch_sub h0 hB]; congr 1; funext h'
      split_ifs with h2
      · rw [← ih, least, min_eq_right]
        by_contra h3; rw [least, min_eq_left (not_le.1 h3).le] at h2; exact lt_irrefl _ h2
      · exact le_antisymm (least_bound h0 h1 hx0 _ _).2 (not_lt.1 h2)
  have h2 : ∃ n, A.least β n x h < 0 := by
    by_contra h3
    push Not at h3
    have h4 : A.debt β x h = 0 := le_antisymm (debt_bound h0 h1 hx0 h).2 (ge_of_tendsto' (least_lim h0 h1 hx0 h) h3)
    exact absurd (show x ≤ A.price β h from le_csSup ⟨B, fun _ hx => hx.2.1⟩ ⟨hx0, hxB, h4⟩) (not_le.2 hx)
  obtain ⟨n, hn⟩ := h2
  cases n with
  | zero => simp [least] at hn
  | succ n =>
    refine ⟨fun m h' => A.least β m x h' < 0, n, ?_⟩
    have h3 : A.next β (A.least β n x) x h < 0 := by
      rw [least] at hn; exact (min_lt_iff.1 hn).resolve_left (lt_irrefl _)
    rw [key] at h3; linarith

lemma avg_nonneg {f : E → ℝ} (hf : ∀ e, 0 ≤ f e) (h : List O) : 0 ≤ A.avg h f :=
  mul_nonneg (inv_nonneg.2 measureReal_nonneg) (integral_nonneg hf)

lemma avg_one {h : List O} (hh : A.law.real (A.at_ h) ≠ 0) (c : ℝ) : A.avg h (fun _ => c) = c := by
  rw [avg, setIntegral_const, smul_eq_mul, inv_mul_cancel_left₀ hh]

lemma time_nonneg (h0 : 0 ≤ β) (S : ℕ → List O → Prop) : ∀ n h, 0 ≤ stretch A β (fun _ _ => 1) S n h
  | 0, _ => le_rfl
  | n + 1, h => avg_nonneg (fun e => by
      have := time_nonneg h0 S n (A.out h.length e :: h)
      split_ifs <;> positivity) h

lemma time_ge (h0 : 0 ≤ β) (S : ℕ → List O → Prop) (n : ℕ) {h : List O} (hh : A.law.real (A.at_ h) ≠ 0) :
    1 ≤ stretch A β (fun _ _ => 1) S (n + 1) h := by
  have h2 := stretch_nice (A := A) (S := S) (f := fun _ _ => 1) h0 zero_le_one (fun _ => measurable_const) (fun _ _ => by simp) n h
  have h3 := avg_le (A := A) (Nice.const 1) h2 le_rfl (fun e => by
    have := time_nonneg (A := A) h0 S n (A.out h.length e :: h)
    have : 0 ≤ β * (if S n (A.out h.length e :: h) then stretch A β (fun _ _ => 1) S n (A.out h.length e :: h) else 0) := by
      split_ifs <;> positivity
    simpa using this) h
  rw [avg_one hh, add_zero] at h3; exact h3

/-- Both together: at a history of positive chance the price is the infimum of (expected loss) / (expected length) over all finite stretches. (At a history of chance 0 it is `B`.) -/
theorem price_isGLB (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {h : List O} (hh : A.law.real (A.at_ h) ≠ 0) :
    IsGLB {q | ∃ S n, q = stretch A β A.loss S (n + 1) h / stretch A β (fun _ _ => 1) S (n + 1) h} (A.price β h) := by
  constructor
  · rintro _ ⟨S, n, rfl⟩
    rw [le_div_iff₀ (zero_lt_one.trans_le (time_ge h0 S n hh))]
    exact price_mul_le h0 h1 hB S (n + 1) h
  · intro c hc
    by_contra h2
    rw [not_le] at h2
    have hcB : c ≤ B := by
      refine (hc ⟨fun _ _ => False, 0, rfl⟩).trans ?_
      rw [div_le_iff₀ (zero_lt_one.trans_le (time_ge h0 _ 0 hh))]
      have h3 : stretch A β (fun _ _ => 1) (fun _ _ => False) (0 + 1) h = 1 := by
        simp [stretch, avg_one hh]
      rw [h3, mul_one]
      have h4 := avg_le (A := A) (f := fun e => A.loss h.length e) (g := fun _ => B)
        ⟨A.loss_meas _, B, fun e => by rw [abs_of_nonneg (A.loss_nonneg _ e)]; exact A.loss_le _ e⟩ (Nice.const B) le_rfl (fun e => by simpa using A.loss_le _ e) h
      rw [avg_one hh, add_zero] at h4
      simpa [stretch] using h4
    obtain ⟨S, n, h3⟩ := price_tight h0 h1 hB h2 hcB
    have h4 := hc ⟨S, n, rfl⟩
    rw [le_div_iff₀ (zero_lt_one.trans_le (time_ge h0 S n hh))] at h4
    linarith
end

end Skill


/-! ### Independent skills: the least price is the Bayes optimum -/

section Many
variable {I O : Type*} [Fintype I] [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} (A : ∀ i, Skill (E i) O B)

/-- The prior over worlds: the courses of different skills are independent. -/
noncomputable def prior : Measure (∀ i, E i) := Measure.pi fun i => (A i).law
instance : IsProbabilityMeasure (prior A) := by unfold prior; infer_instance

/-- What practice number `k` of skill `i` shows in world `ω`. -/
def shows (i : I) (k : ℕ) (ω : ∀ i, E i) : O := (A i).out k (ω i)
/-- What it loses. -/
def loses (i : I) (k : ℕ) (ω : ∀ i, E i) : ℝ := (A i).loss k (ω i)

/-- What the history shows about skill `i`, newest first. -/
noncomputable def about (i : I) : List (I × O) → List O
  | [] => []
  | e :: H => if e.1 = i then e.2 :: about i H else about i H

/-- The rule: practise a skill of least price. -/
def Cheapest (β : ℝ) (r : List (I × O) → I) : Prop := ∀ H j, (A (r H)).price β (about (r H) H) ≤ (A j).price β (about j H)

/-- Expected loss in episode `t`. -/
noncomputable def lossAt (σ : List (I × O) → I) (t : ℕ) : ℝ := ∫ ω, paid (shows A) (loses A) σ ω t ∂prior A

variable {A} {β : ℝ}

theorem cheapest_exists [Nonempty I] (A : ∀ i, Skill (E i) O B) (β : ℝ) : ∃ r, Cheapest A β r := by
  choose r hr using fun H : List (I × O) => Finite.exists_min fun i => (A i).price β (about i H)
  exact ⟨r, hr⟩

lemma about_length (i : I) (H : List (I × O)) : (about i H).length = tries i H := by
  induction H with
  | nil => rfl
  | cons e H ih => rw [about, tries]; split_ifs <;> simp [ih]

lemma about_self (i : I) (o : O) (H : List (I × O)) : about i ((i, o) :: H) = o :: about i H := by simp [about]
lemma about_other {i j : I} (h : i ≠ j) (o : O) (H : List (I × O)) : about j ((i, o) :: H) = about j H := by simp [about, h]

lemma fits_iff (ω : ∀ i, E i) (H : List (I × O)) : fits (shows A) ω H ↔ ω ∈ Set.pi Set.univ fun i => (A i).at_ (about i H) := by
  induction H with
  | nil => simp [fits, about, Skill.at_]
  | cons e H ih =>
    obtain ⟨i, o⟩ := e
    rw [fits, ih, Set.mem_univ_pi, Set.mem_univ_pi]
    constructor
    · rintro ⟨h1, h2⟩ j
      by_cases hj : i = j
      · subst hj; rw [about_self]; exact ⟨h1 i, by rw [about_length]; exact h2⟩
      · rw [about_other hj]; exact h1 j
    · intro h1
      refine ⟨fun j => ?_, ?_⟩
      · by_cases hj : i = j
        · subst hj; have := h1 i; rw [about_self] at this; exact this.1
        · have := h1 j; rwa [about_other hj] at this
      · have := h1 i; rw [about_self] at this; have := this.2; rwa [about_length] at this

lemma cell_eq (σ : List (I × O) → I) (ω0 : ∀ i, E i) (t : ℕ) : {ω | hist (shows A) σ ω t = hist (shows A) σ ω0 t} =
    Set.pi Set.univ fun i => (A i).at_ (about i (hist (shows A) σ ω0 t)) := by
  ext ω
  rw [← fits_iff, Set.mem_ofPred_eq]
  constructor
  · intro h; rw [← h]; exact fits_hist t
  · intro h
    refine (hist_agree (fits_hist t) h fun s hs => ?_).symm
    refine lt_of_lt_of_le ?_ (tries_mono _ (Nat.succ_le_of_lt hs))
    dsimp only; rw [tries_step, ite_eq_left rfl]; exact Nat.lt_succ_self _

variable [MeasurableSingletonClass O] [Countable O]

lemma box_meas (H : List (I × O)) : MeasurableSet (Set.pi Set.univ fun i => (A i).at_ (about i H)) :=
  MeasurableSet.univ_pi fun _ => Skill.at_meas _

/-- On the worlds that fit a history, a function of one skill's course averages as if the others were not there. -/
lemma box_integral (H : List (I × O)) (i : I) {f : E i → ℝ} (hf : Nice f) :
    ∫ ω in Set.pi Set.univ fun j => (A j).at_ (about j H), f (ω i) ∂prior A =
      (prior A).real (Set.pi Set.univ fun i => (A i).at_ (about i H)) * (A i).avg (about i H) f := by
  have h1 : (prior A).real (Set.pi Set.univ fun i => (A i).at_ (about i H)) =
      (∏ j ∈ Finset.univ.erase i, (A j).law.real ((A j).at_ (about j H))) * (A i).law.real ((A i).at_ (about i H)) := by
    rw [Measure.real, prior, Measure.pi_pi, ENNReal.toReal_prod, ← Finset.prod_erase_mul _ _ (Finset.mem_univ i)]; rfl
  rw [h1, mul_assoc, Skill.avg_mul, prior, Measure.restrict_pi_pi]
  have h2 := integral_map (μ := Measure.pi fun j => (A j).law.restrict ((A j).at_ (about j H))) (φ := Function.eval i) (f := f)
    (measurable_pi_apply i).aemeasurable hf.1.aestronglyMeasurable
  simp only [Function.eval] at h2
  rw [← h2, Measure.pi_map_eval, integral_smul_measure, smul_eq_mul, ENNReal.toReal_prod]
  simp [Measure.real]

lemma hist_meas (σ : List (I × O) → I) (t : ℕ) : @Measurable _ _ _ ⊤ fun ω => hist (shows A) σ ω t := by
  let _ : MeasurableSpace (List (I × O)) := ⊤
  refine measurable_to_countable' fun H => ?_
  by_cases h : ∃ ω0, hist (shows A) σ ω0 t = H
  · obtain ⟨ω0, rfl⟩ := h
    have := cell_eq (A := A) σ ω0 t
    change MeasurableSet {ω | hist (shows A) σ ω t = hist (shows A) σ ω0 t}
    rw [this]; exact box_meas _
  · convert MeasurableSet.empty; ext ω; simpa using fun h1 => h ⟨ω, h1⟩

/-- A bounded function of history and world. -/
lemma hist_nice (σ : List (I × O) → I) (t : ℕ) {F : List (I × O) → (∀ i, E i) → ℝ} {C : ℝ} (hm : ∀ H, Measurable (F H)) (hC : ∀ H ω, |F H ω| ≤ C) :
    Nice fun ω => F (hist (shows A) σ ω t) ω := by
  let _ : MeasurableSpace (List (I × O)) := ⊤
  refine ⟨?_, C, fun ω => hC _ _⟩
  have h1 : Measurable fun q : List (I × O) × (∀ i, E i) => F q.1 q.2 := measurable_from_prod_countable_right hm
  exact h1.comp ((hist_meas σ t).prodMk measurable_id)

/-- To compare means it is enough to compare them on the worlds behind each history. -/
lemma by_history (σ : List (I × O) → I) (t : ℕ) {D : (∀ i, E i) → ℝ} (hD : Nice D)
    (h : ∀ ω0, 0 ≤ ∫ ω in {ω | hist (shows A) σ ω t = hist (shows A) σ ω0 t}, D ω ∂prior A) : 0 ≤ ∫ ω, D ω ∂prior A := by
  let _ : MeasurableSpace (List (I × O)) := ⊤
  have hm : ∀ H, MeasurableSet {ω | hist (shows A) σ ω t = H} := fun H => hist_meas (A := A) σ t (measurableSet_singleton H)
  have h1 : (⋃ H, {ω | hist (shows A) σ ω t = H}) = Set.univ := by ext ω; simp
  rw [← setIntegral_univ, ← h1, integral_iUnion hm (fun H H' hne => Set.disjoint_left.2 fun ω h2 h3 => hne (h2.symm.trans h3)) hD.int.integrableOn]
  refine tsum_nonneg fun H => ?_
  by_cases h2 : ∃ ω0, hist (shows A) σ ω0 t = H
  · obtain ⟨ω0, rfl⟩ := h2; exact h ω0
  · rw [show {ω | hist (shows A) σ ω t = H} = ∅ by ext ω; simpa using fun h3 => h2 ⟨ω, h3⟩]; simp

/-- One episode, seen from history `H`: the mean of (loss − `x` + β φ(what is then known of the skill) + `c`). -/
lemma step_mean (σ : List (I × O) → I) (ω0 : ∀ i, E i) (t : ℕ) {φ : List O → ℝ} {C x c : ℝ} (hφ : ∀ h, |φ h| ≤ C) {i : I} :
    ∫ ω in {ω | hist (shows A) σ ω t = hist (shows A) σ ω0 t}, (loses A i (tries i (hist (shows A) σ ω0 t)) ω - x +
        β * φ (shows A i (tries i (hist (shows A) σ ω0 t)) ω :: about i (hist (shows A) σ ω0 t)) + c) ∂prior A =
      (prior A).real {ω | hist (shows A) σ ω t = hist (shows A) σ ω0 t} * ((A i).next β φ x (about i (hist (shows A) σ ω0 t)) + c) := by
  rw [cell_eq]
  have hn := Skill.nice_step (A := A i) (β := β) hφ x (about i (hist (shows A) σ ω0 t))
  have h1 := box_integral (A := A) (hist (shows A) σ ω0 t) i hn
  rw [about_length] at h1
  have hn' : Nice fun ω : ∀ i, E i => loses A i (tries i (hist (shows A) σ ω0 t)) ω - x +
        β * φ (shows A i (tries i (hist (shows A) σ ω0 t)) ω :: about i (hist (shows A) σ ω0 t)) := by
    rw [about_length] at hn; exact ⟨hn.1.comp (measurable_pi_apply i), hn.2.imp fun C h e => h _⟩
  rw [integral_add hn'.int (Nice.const c).int, setIntegral_const, smul_eq_mul, mul_add]
  refine congrArg (· + _) (h1.trans ?_)
  rw [Skill.next, about_length]

end Many


/-! #### Sums on one tape -/

lemma sum_ge_of_rank {S : Type*} {a : S → ℝ} {G : ℕ → ℝ} : ∀ (T : ℕ) (s : Finset S), s.card = T →
    (∀ t < T, (s.filter fun x => a x < G t).card ≤ t) → ∑ t ∈ Finset.range T, G t ≤ ∑ x ∈ s, a x
  | 0, s, hs, _ => by rw [Finset.card_eq_zero.1 hs]; simp
  | T + 1, s, hs, h => by
    obtain ⟨x, hx, h1⟩ : ∃ x ∈ s, G T ≤ a x := by
      by_contra h2; push Not at h2
      have := h T T.lt_succ_self
      rw [Finset.filter_true_of_mem h2, hs] at this; omega
    rw [Finset.sum_range_succ, ← Finset.sum_erase_add _ _ hx]
    refine add_le_add (sum_ge_of_rank T (s.erase x) (by rw [Finset.card_erase_of_mem hx, hs]; rfl) fun t ht => ?_) h1
    exact (Finset.card_le_card (Finset.filter_subset_filter _ (Finset.erase_subset _ _))).trans (h t (ht.trans T.lt_succ_self))

lemma sum_discount {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) {x : ℕ → ℝ} (h : ∀ n, 0 ≤ ∑ t ∈ Finset.range n, x t) (n : ℕ) :
    0 ≤ ∑ t ∈ Finset.range n, β ^ t * x t := by
  suffices h2 : β ^ n * ∑ t ∈ Finset.range n, x t ≤ ∑ t ∈ Finset.range n, β ^ t * x t from (mul_nonneg (pow_nonneg h0 n) (h n)).trans h2
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ (fun t => β ^ t * x t)]
    calc β ^ (n + 1) * ∑ t ∈ Finset.range (n + 1), x t ≤ β ^ n * ∑ t ∈ Finset.range (n + 1), x t :=
          mul_le_mul_of_nonneg_right (pow_le_pow_of_le_one h0 h1 n.le_succ) (h _)
      _ = β ^ n * ∑ t ∈ Finset.range n, x t + β ^ n * x n := by rw [Finset.sum_range_succ, mul_add]
      _ ≤ _ := by linarith

namespace Skill
variable {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} (A : Skill E O B)
/-- The highest price seen before `h`. -/
noncomputable def top (β : ℝ) : List O → ℝ
  | [] => 0
  | _ :: h => max (top β h) (A.price β h)
end Skill

section Many
variable {I O : Type*} [Fintype I] [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B}
  {β : ℝ} [MeasurableSingletonClass O] [Countable O]

variable (A β) in
/-- The highest least price met so far by the rule. -/
noncomputable def low (r : List (I × O) → I) : List (I × O) → ℝ
  | [] => 0
  | _ :: H => max (low r H) ((A (r H)).price β (about (r H) H))

variable (A β) in
/-- What agent `σ` is charged for its next practice: the highest price that skill has had. -/
noncomputable def fee (σ : List (I × O) → I) (H : List (I × O)) : ℝ := max ((A (σ H)).top β (about (σ H) H)) ((A (σ H)).price β (about (σ H) H))

/-- The outcomes of a skill's first `k` practices, newest first. -/
def pre (S : Skill (E i) O B) (e : E i) : ℕ → List O
  | 0 => []
  | k + 1 => S.out k e :: pre S e k

lemma about_hist (σ : List (I × O) → I) (ω : ∀ i, E i) (i : I) (t : ℕ) :
    about i (hist (shows A) σ ω t) = pre (A i) (ω i) (tries i (hist (shows A) σ ω t)) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [tries_step]
    by_cases h : σ (hist (shows A) σ ω t) = i
    · rw [ite_eq_left h, pre, ← ih, hist, h, about_self]; rfl
    · rw [ite_eq_right h, add_zero, ← ih, hist, about_other h]

lemma top_mono (S : Skill (E i) O B) (e : E i) : Monotone fun k => S.top β (pre S e k) :=
  monotone_nat_of_le_succ fun _ => le_max_left _ _

lemma low_mono (r : List (I × O) → I) (ω : ∀ i, E i) : Monotone fun t => low A β r (hist (shows A) r ω t) :=
  monotone_nat_of_le_succ fun _ => le_max_left _ _

/-- How many of the first `T` practices lie within the counts `c`. -/
lemma count_within (σ : List (I × O) → I) (ω : ∀ i, E i) (c : I → ℕ) (T : ℕ) :
    ((Finset.range T).filter fun s => tries (σ (hist (shows A) σ ω s)) (hist (shows A) σ ω s) < c (σ (hist (shows A) σ ω s))).card =
      ∑ i, min (c i) (tries i (hist (shows A) σ ω T)) := by
  induction T with
  | zero => simp [hist, tries]
  | succ T ih =>
    set i := σ (hist (shows A) σ ω T) with hi
    rw [Finset.range_add_one, Finset.filter_insert]
    have h1 : ∑ j, min (c j) (tries j (hist (shows A) σ ω (T + 1))) = ∑ j, min (c j) (tries j (hist (shows A) σ ω T)) +
        if tries i (hist (shows A) σ ω T) < c i then 1 else 0 := by
      have h2 : ∀ j, min (c j) (tries j (hist (shows A) σ ω (T + 1))) = min (c j) (tries j (hist (shows A) σ ω T)) +
          if j = i then (if tries i (hist (shows A) σ ω T) < c i then 1 else 0) else 0 := by
        intro j; rw [tries_step]
        by_cases hj : j = i
        · subst hj; rw [ite_eq_left rfl, ite_eq_left rfl]; split_ifs <;> omega
        · rw [ite_eq_right fun h => hj h.symm, ite_eq_right hj]; rfl
      rw [Finset.sum_congr rfl fun j _ => h2 j, Finset.sum_add_distrib]; simp
    rw [h1, ← ih]
    split_ifs
    · rw [Finset.card_insert_of_notMem (by simp)]
    · rfl

variable (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B)
include h0 h1 hB

lemma top_mem (i : I) (h : List O) : 0 ≤ (A i).top β h ∧ (A i).top β h ≤ B := by
  induction h with
  | nil => exact ⟨le_rfl, hB⟩
  | cons o h ih => exact ⟨ih.1.trans (le_max_left _ _), max_le ih.2 (Skill.price_mem h0 h1 hB h).2⟩

lemma low_mem (r : List (I × O) → I) (H : List (I × O)) : 0 ≤ low A β r H ∧ low A β r H ≤ B := by
  induction H with
  | nil => exact ⟨le_rfl, hB⟩
  | cons e H ih => exact ⟨ih.1.trans (le_max_left _ _), max_le ih.2 (Skill.price_mem h0 h1 hB _).2⟩

/-- In every world: the prices met by the rule, put in order, are the least that any agent can be charged. -/
lemma low_le_fee {r : List (I × O) → I} (hr : Cheapest A β r) (σ : List (I × O) → I) (ω : ∀ i, E i) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * low A β r (hist (shows A) r ω (t + 1)) ≤ ∑ t ∈ Finset.range n, β ^ t * fee A β σ (hist (shows A) σ ω t) := by
  have h2 := sum_discount h0 h1.le (x := fun t => fee A β σ (hist (shows A) σ ω t) - low A β r (hist (shows A) r ω (t + 1))) (fun T => ?_) n
  · simp only [mul_sub, Finset.sum_sub_distrib] at h2; linarith
  rw [Finset.sum_sub_distrib, sub_nonneg]
  refine sum_ge_of_rank T _ (Finset.card_range T) fun t ht => ?_
  clear ht
  -- the episode in which this level was first met
  have hex : low A β r (hist (shows A) r ω (t + 1)) = 0 ∨ ∃ s ≤ t, low A β r (hist (shows A) r ω (t + 1)) =
      (A (r (hist (shows A) r ω s))).price β (about (r (hist (shows A) r ω s)) (hist (shows A) r ω s)) := by
    induction t with
    | zero => 
      rcases max_choice (low A β r (hist (shows A) r ω 0)) ((A (r (hist (shows A) r ω 0))).price β (about (r (hist (shows A) r ω 0)) (hist (shows A) r ω 0))) with h | h
      · exact Or.inl h
      · exact Or.inr ⟨0, le_rfl, h⟩
    | succ t ih =>
      rcases max_choice (low A β r (hist (shows A) r ω (t + 1))) ((A (r (hist (shows A) r ω (t + 1)))).price β (about (r (hist (shows A) r ω (t + 1))) (hist (shows A) r ω (t + 1)))) with h | h
      · have h3 : low A β r (hist (shows A) r ω (t + 1 + 1)) = low A β r (hist (shows A) r ω (t + 1)) := h
        rw [h3]; exact ih.imp id fun ⟨s, hs, h4⟩ => ⟨s, hs.trans t.le_succ, h4⟩
      · exact Or.inr ⟨t + 1, le_rfl, h⟩
  rcases hex with h3 | ⟨s0, hs0, h3⟩
  · rw [Finset.filter_eq_empty_iff.2]; · simp
    intro s _; rw [h3, not_lt]; exact (top_mem h0 h1 hB _ _).1.trans (le_max_left _ _)
  · refine le_trans (Finset.card_le_card ?_) ((count_within (A := A) σ ω (fun i => tries i (hist (shows A) r ω s0)) T).trans_le
      ((Finset.sum_le_sum fun i _ => min_le_left _ _).trans (by rw [sum_tries, hist_length]; exact hs0)))
    refine Finset.monotone_filter_right _ fun s _ hs => ?_
    by_contra h4
    rw [not_lt] at h4
    refine absurd hs (not_lt.2 ?_)
    rw [h3]
    set i := σ (hist (shows A) σ ω s)
    refine (hr _ i).trans ?_
    rw [fee, about_hist, about_hist]
    exact (le_max_right _ _).trans (top_mono (β := β) (A i) (ω i) (Nat.succ_le_succ h4))

/-- Sum of what could still be saved on each skill at its own highest price. -/
lemma debt_sum_bound {x : I → ℝ} (hx : ∀ i, 0 ≤ x i ∧ x i ≤ B) (H : List (I × O)) :
    -(Fintype.card I * (B / (1 - β))) ≤ ∑ i, (A i).debt β (x i) (about i H) ∧ ∑ i, (A i).debt β (x i) (about i H) ≤ 0 := by
  have hb : 0 < 1 - β := by linarith
  refine ⟨?_, Finset.sum_nonpos fun i _ => (Skill.debt_bound h0 h1 (hx i).1 _).2⟩
  calc _ = ∑ _i : I, -(B / (1 - β)) := by simp
    _ ≤ _ := Finset.sum_le_sum fun i _ => (neg_le_neg (div_le_div_of_nonneg_right (hx i).2 hb.le)).trans (Skill.debt_bound h0 h1 (hx i).1 _).1

lemma pot_abs {x : I → ℝ} (hx : ∀ i, 0 ≤ x i ∧ x i ≤ B) (H : List (I × O)) :
    |∑ i, (A i).debt β (x i) (about i H)| ≤ Fintype.card I * (B / (1 - β)) := by
  have h2 := debt_sum_bound (A := A) h0 h1 hB hx H
  have hb : 0 < 1 - β := by linarith
  exact abs_le.2 ⟨h2.1, h2.2.trans (by positivity)⟩

/-- One episode of any agent, for a potential `Φ` that moves only with the practised skill. -/
lemma history_step (σ : List (I × O) → I) (t : ℕ) (ω0 : ∀ i, E i) {Φ ch : List (I × O) → ℝ} {φ : List O → ℝ} {C c : ℝ} (hφ : ∀ h, |φ h| ≤ C)
    (hΦ : ∀ o, Φ ((σ (hist (shows A) σ ω0 t), o) :: hist (shows A) σ ω0 t) = φ (o :: about (σ (hist (shows A) σ ω0 t)) (hist (shows A) σ ω0 t)) + c) :
    ∫ ω in {ω | hist (shows A) σ ω t = hist (shows A) σ ω0 t}, (paid (shows A) (loses A) σ ω t - ch (hist (shows A) σ ω t)
      + β * Φ (hist (shows A) σ ω (t + 1)) - Φ (hist (shows A) σ ω t)) ∂prior A =
    (prior A).real {ω | hist (shows A) σ ω t = hist (shows A) σ ω0 t} *
      ((A (σ (hist (shows A) σ ω0 t))).next β φ (ch (hist (shows A) σ ω0 t)) (about (σ (hist (shows A) σ ω0 t)) (hist (shows A) σ ω0 t))
        + (β * c - Φ (hist (shows A) σ ω0 t))) := by
  rw [← step_mean (A := A) (β := β) σ ω0 t hφ]
  refine setIntegral_congr_fun (by rw [cell_eq]; exact box_meas _) fun ω hω => ?_
  have hω : hist (shows A) σ ω t = hist (shows A) σ ω0 t := hω
  rw [hist, paid, hω, hΦ]; ring

lemma step_nice (σ : List (I × O) → I) (t : ℕ) {Φ ch : List (I × O) → ℝ} {C D : ℝ} (hΦ : ∀ H, |Φ H| ≤ C) (hch : ∀ H, |ch H| ≤ D) :
    Nice (paid (shows A) (loses A) σ · t) ∧ Nice (fun ω => ch (hist (shows A) σ ω t)) ∧ Nice (fun ω => Φ (hist (shows A) σ ω t)) :=
  ⟨hist_nice (F := fun H ω => loses A (σ H) (tries (σ H) H) ω) (C := B) σ t (fun H => ((A _).loss_meas _).comp (measurable_pi_apply _))
      fun H ω => by rw [loses, abs_of_nonneg ((A _).loss_nonneg _ _)]; exact (A _).loss_le _ _,
    hist_nice (F := fun H _ => ch H) σ t (fun H => measurable_const) fun H _ => hch H,
    hist_nice (F := fun H _ => Φ H) σ t (fun H => measurable_const) fun H _ => hΦ H⟩

lemma fee_abs (σ : List (I × O) → I) (H : List (I × O)) : |fee A β σ H| ≤ B := by
  have h2 := top_mem (A := A) h0 h1 hB (σ H) (about (σ H) H)
  have h3 := Skill.price_mem (A := A (σ H)) h0 h1 hB (about (σ H) H)
  rw [fee, abs_of_nonneg (h2.1.trans (le_max_left _ _))]; exact max_le h2.2 h3.2

/-- Any agent pays at least its fees. -/
lemma fee_step (σ : List (I × O) → I) (t : ℕ) :
    0 ≤ ∫ ω, (paid (shows A) (loses A) σ ω t - fee A β σ (hist (shows A) σ ω t)
      + β * ∑ i, (A i).debt β ((A i).top β (about i (hist (shows A) σ ω (t + 1)))) (about i (hist (shows A) σ ω (t + 1)))
      - ∑ i, (A i).debt β ((A i).top β (about i (hist (shows A) σ ω t))) (about i (hist (shows A) σ ω t))) ∂prior A := by
  set Φ : List (I × O) → ℝ := fun H => ∑ i, (A i).debt β ((A i).top β (about i H)) (about i H) with hΦd
  have hΦ : ∀ H, |Φ H| ≤ _ := fun H => pot_abs (A := A) h0 h1 hB (fun i => top_mem h0 h1 hB i (about i H)) H
  have hn := step_nice (A := A) h0 h1 hB σ t hΦ (fee_abs (A := A) h0 h1 hB σ)
  have hn' := step_nice (A := A) h0 h1 hB σ (t + 1) hΦ (fee_abs (A := A) h0 h1 hB σ)
  refine by_history σ t (((hn.1.sub hn.2.1).add (hn'.2.2.smul β)).sub hn.2.2) fun ω0 => ?_
  set H := hist (shows A) σ ω0 t with hH
  set i := σ H with hi
  have hf := top_mem (A := A) h0 h1 hB i (about i H)
  have hp := Skill.price_mem (A := A i) h0 h1 hB (about i H)
  have hx : 0 ≤ fee A β σ H := hf.1.trans (le_max_left _ _)
  have hc : ∑ j ∈ Finset.univ.erase i, (A j).debt β ((A j).top β (about j H)) (about j H) ≤ 0 :=
    Finset.sum_nonpos fun j _ => (Skill.debt_bound h0 h1 (top_mem h0 h1 hB j _).1 _).2
  rw [history_step h0 h1 hB σ t ω0 (Φ := Φ) (ch := fee A β σ) (φ := (A i).debt β (fee A β σ H))
    (c := ∑ j ∈ Finset.univ.erase i, (A j).debt β ((A j).top β (about j H)) (about j H)) (Skill.debt_abs h0 h1 hx) (fun o => ?_)]
  · refine mul_nonneg measureReal_nonneg ?_
    have h2 : (A i).debt β (fee A β σ H) (about i H) ≤ (A i).next β ((A i).debt β (fee A β σ H)) (fee A β σ H) (about i H) := by
      conv_lhs => rw [Skill.debt_eq h0 h1 hx]
      exact min_le_right _ _
    have h3 : (A i).debt β ((A i).top β (about i H)) (about i H) ≤ (A i).debt β (fee A β σ H) (about i H) := by
      rcases max_choice ((A i).top β (about i H)) ((A i).price β (about i H)) with h | h
      · rw [show fee A β σ H = _ from h]
      · rw [show fee A β σ H = _ from h, Skill.debt_below h0 h1 hB hp.1 le_rfl]; exact (Skill.debt_bound h0 h1 hf.1 _).2
    have h4 : Φ H = (A i).debt β ((A i).top β (about i H)) (about i H) + ∑ j ∈ Finset.univ.erase i, (A j).debt β ((A j).top β (about j H)) (about j H) :=
      (Finset.add_sum_erase _ _ (Finset.mem_univ i)).symm
    rw [h4]; nlinarith
  · rw [hΦd]; dsimp only
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), about_self]
    refine congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun j hj => ?_)
    rw [about_other (Finset.ne_of_mem_erase hj).symm]

/-- While the rule works one skill off, every other skill still costs at least the highest level met. -/
lemma low_others {r : List (I × O) → I} (hr : Cheapest A β r) (ω : ∀ i, E i) (t : ℕ) :
    ∃ k, ∀ j ≠ k, low A β r (hist (shows A) r ω t) ≤ (A j).price β (about j (hist (shows A) r ω t)) := by
  induction t with
  | zero => exact ⟨r [], fun j _ => (Skill.price_mem h0 h1 hB _).1⟩
  | succ t ih =>
    obtain ⟨k, hk⟩ := ih
    refine ⟨r (hist (shows A) r ω t), fun j hj => ?_⟩
    rw [hist, about_other hj.symm, low]
    refine max_le ?_ (hr _ j)
    by_cases h2 : j = k
    · subst h2; exact (hk _ hj.symm).trans (hr _ j)
    · exact hk j h2

/-- The cheapest rule pays at most the least prices. -/
lemma low_step {r : List (I × O) → I} (hr : Cheapest A β r) (t : ℕ) :
    ∫ ω, (paid (shows A) (loses A) r ω t - low A β r (hist (shows A) r ω (t + 1))
      + β * ∑ i, (A i).debt β (low A β r (hist (shows A) r ω (t + 1))) (about i (hist (shows A) r ω (t + 1)))
      - ∑ i, (A i).debt β (low A β r (hist (shows A) r ω t)) (about i (hist (shows A) r ω t))) ∂prior A ≤ 0 := by
  set Φ : List (I × O) → ℝ := fun H => ∑ i, (A i).debt β (low A β r H) (about i H) with hΦd
  set ch : List (I × O) → ℝ := fun H => max (low A β r H) ((A (r H)).price β (about (r H) H)) with hchd
  have hl := low_mem (A := A) h0 h1 hB r
  have hΦ : ∀ H, |Φ H| ≤ _ := fun H => pot_abs (A := A) h0 h1 hB (fun _ => hl H) H
  have hch0 : ∀ H, 0 ≤ ch H ∧ ch H ≤ B := fun H => ⟨(hl H).1.trans (le_max_left _ _), max_le (hl H).2 (Skill.price_mem h0 h1 hB _).2⟩
  have hch : ∀ H, |ch H| ≤ B := fun H => by rw [abs_of_nonneg (hch0 H).1]; exact (hch0 H).2
  have hn := step_nice (A := A) h0 h1 hB r t hΦ hch
  have hn' := step_nice (A := A) h0 h1 hB r (t + 1) hΦ hch
  rw [← neg_nonneg, ← integral_neg]
  refine by_history r t (((hn.1.sub hn.2.1).add (hn'.2.2.smul β)).sub hn.2.2).neg fun ω0 => ?_
  rw [integral_neg, neg_nonneg]
  set H := hist (shows A) r ω0 t with hH
  set i := r H with hi
  have hc : ∑ j ∈ Finset.univ.erase i, (A j).debt β (ch H) (about j H) ≤ 0 :=
    Finset.sum_nonpos fun j _ => (Skill.debt_bound h0 h1 (hch0 H).1 _).2
  refine (history_step h0 h1 hB r t ω0 (Φ := Φ) (ch := ch) (φ := (A i).debt β (ch H))
    (c := ∑ j ∈ Finset.univ.erase i, (A j).debt β (ch H) (about j H)) (Skill.debt_abs h0 h1 (hch0 H).1) (fun o => ?_)).trans_le ?_
  · rw [hΦd]; dsimp only
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), about_self]
    refine congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun j hj => ?_)
    rw [about_other (Finset.ne_of_mem_erase hj).symm]; rfl
  · refine mul_nonpos_of_nonneg_of_nonpos measureReal_nonneg ?_
    have h2 := Skill.next_above (A := A i) h0 h1 hB (hch0 H).2 (h := about i H) (le_max_right _ _)
    rw [h2.1]
    rcases le_total (low A β r H) ((A i).price β (about i H)) with h3 | h3
    · have h4 : Φ H = 0 := Finset.sum_eq_zero fun j _ => Skill.debt_below h0 h1 hB (hl H).1 (h3.trans (hr H j))
      rw [h2.2 (max_eq_right h3), h4]; nlinarith
    · have h4 : ch H = low A β r H := max_eq_left h3
      have h5 : ∑ j ∈ Finset.univ.erase i, (A j).debt β (low A β r H) (about j H) = 0 := by
        obtain ⟨k, hk⟩ := low_others h0 h1 hB hr ω0 t
        refine Finset.sum_eq_zero fun j hj => Skill.debt_below h0 h1 hB (hl H).1 ?_
        by_cases h6 : j = k
        · subst h6; exact (hk i (Finset.ne_of_mem_erase hj).symm).trans (hr H j)
        · exact hk j h6
      have h6 : Φ H = (A i).debt β (low A β r H) (about i H) := by
        rw [hΦd]; dsimp only; rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), h5, add_zero]
      rw [h6, h4]; rw [h5]; simp

omit h0 h1 hB in
lemma telescope {x f p : ℕ → ℝ} (h0 : 0 ≤ β) (h : ∀ t, 0 ≤ x t - f t + β * p (t + 1) - p t) (n : ℕ) :
    p 0 + ∑ t ∈ Finset.range n, β ^ t * f t ≤ ∑ t ∈ Finset.range n, β ^ t * x t + β ^ n * p n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, pow_succ]
    nlinarith [mul_nonneg (pow_nonneg h0 n) (h n)]

/-- Independent skills, each with any course at all: whatever the agent `σ` and the number `n` of episodes counted, the rule that practises a skill of least price
loses no more in discounted total, up to a remainder that vanishes with `n`. -/
theorem cheapest_le {r : List (I × O) → I} (hr : Cheapest A β r) (σ : List (I × O) → I) (n : ℕ) :
    ∑ t ∈ Finset.range n, β ^ t * lossAt A r t ≤ ∑ t ∈ Finset.range n, β ^ t * lossAt A σ t + β ^ n * (Fintype.card I * (B / (1 - β))) := by
  set P : List (I × O) → ℝ := fun H => ∑ i, (A i).debt β (low A β r H) (about i H) with hP
  set Q : List (I × O) → ℝ := fun H => ∑ i, (A i).debt β ((A i).top β (about i H)) (about i H) with hQ
  have hl := low_mem (A := A) h0 h1 hB r
  have hlb : ∀ H, |low A β r H| ≤ B := fun H => by rw [abs_of_nonneg (hl H).1]; exact (hl H).2
  have hPb : ∀ H, |P H| ≤ _ := fun H => pot_abs (A := A) h0 h1 hB (fun _ => hl H) H
  have hQb : ∀ H, |Q H| ≤ _ := fun H => pot_abs (A := A) h0 h1 hB (fun i => top_mem h0 h1 hB i (about i H)) H
  have nr := fun t => step_nice (A := A) h0 h1 hB r t hPb hlb
  have ns := fun t => step_nice (A := A) h0 h1 hB σ t hQb (fee_abs (A := A) h0 h1 hB σ)
  have k1 := telescope (β := β) (x := fun t => lossAt A σ t) (f := fun t => ∫ ω, fee A β σ (hist (shows A) σ ω t) ∂prior A)
    (p := fun t => ∫ ω, Q (hist (shows A) σ ω t) ∂prior A) h0 (fun t => by
      have h2 := fee_step (A := A) h0 h1 hB σ t
      rw [integral_sub (((ns t).1.sub (ns t).2.1).add ((ns (t + 1)).2.2.smul β)).int (ns t).2.2.int,
        integral_add ((ns t).1.sub (ns t).2.1).int ((ns (t + 1)).2.2.smul β).int, integral_sub (ns t).1.int (ns t).2.1.int, integral_const_mul] at h2
      exact h2) n
  have k2 := telescope (β := β) (x := fun t => -lossAt A r t) (f := fun t => -∫ ω, low A β r (hist (shows A) r ω (t + 1)) ∂prior A)
    (p := fun t => -∫ ω, P (hist (shows A) r ω t) ∂prior A) h0 (fun t => by
      have h2 := low_step (A := A) h0 h1 hB hr t
      rw [integral_sub (((nr t).1.sub (nr (t + 1)).2.1).add ((nr (t + 1)).2.2.smul β)).int (nr t).2.2.int,
        integral_add ((nr t).1.sub (nr (t + 1)).2.1).int ((nr (t + 1)).2.2.smul β).int, integral_sub (nr t).1.int (nr (t + 1)).2.1.int, integral_const_mul] at h2
      have h3 : lossAt A r t = ∫ ω, paid (shows A) (loses A) r ω t ∂prior A := rfl
      rw [← h3] at h2; linarith) n
  have k3 : ∑ t ∈ Finset.range n, β ^ t * ∫ ω, low A β r (hist (shows A) r ω (t + 1)) ∂prior A ≤
      ∑ t ∈ Finset.range n, β ^ t * ∫ ω, fee A β σ (hist (shows A) σ ω t) ∂prior A := by
    simp only [← integral_const_mul]
    rw [← integral_finsetSum _ fun t _ => ((nr (t + 1)).2.1.smul _).int, ← integral_finsetSum _ fun t _ => ((ns t).2.1.smul _).int]
    exact integral_mono (Nice.sum fun t _ => (nr (t + 1)).2.1.smul _).int (Nice.sum fun t _ => (ns t).2.1.smul _).int
      fun ω => low_le_fee h0 h1 hB hr σ ω n
  have k4 : ∫ ω, P (hist (shows A) r ω 0) ∂prior A = 0 := by simp [hist, hP, low, Skill.debt_zero h0 h1]
  have k5 : ∫ ω, Q (hist (shows A) σ ω 0) ∂prior A = 0 := by simp [hist, hQ, about, Skill.top, Skill.debt_zero h0 h1]
  have k6 : ∫ ω, Q (hist (shows A) σ ω n) ∂prior A ≤ 0 :=
    integral_nonpos fun ω => (debt_sum_bound (A := A) h0 h1 hB (fun i => top_mem h0 h1 hB i _) _).2
  have k7 : -(Fintype.card I * (B / (1 - β))) ≤ ∫ ω, P (hist (shows A) r ω n) ∂prior A := by
    have := integral_mono (μ := prior A) (Nice.const _).int (nr n).2.2.int fun ω => (debt_sum_bound (A := A) h0 h1 hB (fun _ => hl _) (hist (shows A) r ω n)).1
    simpa using this
  have hbn := pow_nonneg h0 n
  simp only [mul_neg, Finset.sum_neg_distrib] at k2
  nlinarith [mul_le_mul_of_nonneg_left k6 hbn, mul_le_mul_of_nonneg_left k7 hbn]

end Many


section Life
variable {I O : Type*} [Fintype I] [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B}
  {β : ℝ} [MeasurableSingletonClass O] [Countable O]

lemma lossAt_mem (σ : List (I × O) → I) (t : ℕ) : 0 ≤ lossAt A σ t ∧ lossAt A σ t ≤ B := by
  have hn : Nice (paid (shows A) (loses A) σ · t) := hist_nice (F := fun H ω => loses A (σ H) (tries (σ H) H) ω) (C := B) σ t
    (fun H => ((A _).loss_meas _).comp (measurable_pi_apply _)) fun H ω => by rw [loses, abs_of_nonneg ((A _).loss_nonneg _ _)]; exact (A _).loss_le _ _
  refine ⟨integral_nonneg fun ω => (A _).loss_nonneg _ _, ?_⟩
  have h2 := integral_mono (μ := prior A) hn.int (Nice.const B).int fun ω => (A _).loss_le _ _
  rwa [integral_const, probReal_univ, one_smul] at h2

/-- With discount and no last episode the rule of least price is a Bayes optimum: no agent has a smaller expected discounted loss. As loss is a constant minus
pay, none has a larger expected discounted pay. -/
theorem cheapest_optimal (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) {r : List (I × O) → I} (hr : Cheapest A β r) (σ : List (I × O) → I) :
    ∑' t, β ^ t * lossAt A r t ≤ ∑' t, β ^ t * lossAt A σ t := by
  have hs : ∀ σ : List (I × O) → I, Summable fun t => β ^ t * lossAt A σ t := fun σ =>
    Summable.of_nonneg_of_le (fun t => mul_nonneg (pow_nonneg h0 t) (lossAt_mem σ t).1)
      (fun t => mul_le_mul_of_nonneg_left (lossAt_mem σ t).2 (pow_nonneg h0 t)) ((summable_geometric_of_lt_one h0 h1).mul_right B)
  have h2 := (hs σ).hasSum.tendsto_sum_nat.add ((tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).mul_const ((Fintype.card I : ℝ) * (B / (1 - β))))
  rw [zero_mul, add_zero] at h2
  exact le_of_tendsto_of_tendsto' (hs r).hasSum.tendsto_sum_nat h2 fun n => cheapest_le h0 h1 hB hr σ n

variable (A) in
/-- The loss of the best practice there is in world `ω`: `B` minus the best pay of any skill at any stage. -/
noncomputable def floor (ω : ∀ i, E i) : ℝ := ⨅ p : I × ℕ, loses A p.1 p.2 ω

variable (A) in
/-- Expected pay lost over `N` episodes against having the best pay of the world in every one of them. -/
noncomputable def shortfall (σ : List (I × O) → I) (N : ℕ) : ℝ := ∑ t ∈ Finset.range N, (lossAt A σ t - ∫ ω, floor A ω ∂prior A)

lemma floor_le (ω : ∀ i, E i) (i : I) (k : ℕ) : floor A ω ≤ loses A i k ω :=
  ciInf_le ⟨0, by rintro _ ⟨p, rfl⟩; exact (A _).loss_nonneg _ _⟩ (i, k)

lemma floor_nice [Nonempty I] : Nice (floor A) := by
  refine ⟨Measurable.iInf fun p => ((A _).loss_meas _).comp (measurable_pi_apply _), B, fun ω => ?_⟩
  rw [abs_of_nonneg (show 0 ≤ floor A ω from le_ciInf fun p => (A _).loss_nonneg _ _)]
  obtain ⟨i⟩ := ‹Nonempty I›
  exact (floor_le ω i 0).trans ((A i).loss_le _ _)

lemma floor_le_lossAt [Nonempty I] (σ : List (I × O) → I) (t : ℕ) : ∫ ω, floor A ω ∂prior A ≤ lossAt A σ t :=
  integral_mono floor_nice.int (hist_nice (F := fun H ω => loses A (σ H) (tries (σ H) H) ω) (C := B) σ t
    (fun H => ((A _).loss_meas _).comp (measurable_pi_apply _)) fun H ω => by
      rw [loses, abs_of_nonneg ((A _).loss_nonneg _ _)]; exact (A _).loss_le _ _).int fun ω => floor_le ω _ _

/-- The skill practised in episode `u`, read off a longer history. -/
noncomputable def chosen (i0 : I) (u : ℕ) : List (I × O) → I
  | [] => i0
  | e :: H => if H.length = u then e.1 else chosen i0 u H

/-- Follow `σ` for `N` episodes, then repeat for ever the skill it practised in episode `u`. -/
noncomputable def goOn (i0 : I) (σ : List (I × O) → I) (N u : ℕ) (H : List (I × O)) : I := if H.length < N then σ H else chosen i0 u H

variable {i0 : I} {σ : List (I × O) → I} {N u : ℕ}

lemma goOn_hist (ω : ∀ i, E i) {t : ℕ} (ht : t ≤ N) : hist (shows A) (goOn i0 σ N u) ω t = hist (shows A) σ ω t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have h1 : goOn i0 σ N u (hist (shows A) σ ω t) = σ (hist (shows A) σ ω t) := by rw [goOn, hist_length, ite_eq_left (by omega)]
    rw [hist, ih (by omega), h1]; rfl

lemma chosen_hist (ω : ∀ i, E i) {t : ℕ} (ht : u < t) : chosen i0 u (hist (shows A) σ ω t) = σ (hist (shows A) σ ω u) := by
  induction t with
  | zero => omega
  | succ t ih =>
    rw [hist, chosen, hist_length]
    split_ifs with h
    · rw [h]
    · exact ih (by omega)

/-- If practice never makes a skill worse, repeating an earlier choice loses no more than it did then. -/
lemma goOn_loss (hA : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e) (hu : u < N) (t : ℕ) :
    lossAt A (goOn i0 σ N u) t ≤ if t < N then lossAt A σ t else lossAt A σ u := by
  have hn : ∀ (σ : List (I × O) → I) t, Nice (paid (shows A) (loses A) σ · t) := fun σ t =>
    hist_nice (F := fun H ω => loses A (σ H) (tries (σ H) H) ω) (C := B) σ t
      (fun H => ((A _).loss_meas _).comp (measurable_pi_apply _)) fun H ω => by rw [loses, abs_of_nonneg ((A _).loss_nonneg _ _)]; exact (A _).loss_le _ _
  split_ifs with ht
  · refine le_of_eq (integral_congr_ae (ae_of_all _ fun ω => ?_))
    dsimp only
    rw [paid, paid, goOn_hist ω ht.le, goOn, hist_length, ite_eq_left ht]
  · refine integral_mono (hn _ t).int (hn σ u).int fun ω => ?_
    dsimp only
    have h1 : goOn i0 σ N u (hist (shows A) (goOn i0 σ N u) ω t) = σ (hist (shows A) σ ω u) := by
      have h2 := chosen_hist (A := A) (i0 := i0) (σ := goOn i0 σ N u) ω (show u < t by omega)
      rw [goOn, hist_length, ite_eq_right ht, h2, goOn_hist ω hu.le, goOn, hist_length, ite_eq_left hu]
    rw [paid, paid, h1, loses, loses]
    refine antitone_nat_of_succ_le (f := fun k => (A (σ (hist (shows A) σ ω u))).loss k (ω (σ (hist (shows A) σ ω u)))) (fun k => hA _ k _) ?_
    rw [← goOn_hist (A := A) (i0 := i0) (σ := σ) (N := N) (u := u) ω hu.le]
    exact tries_mono (y := shows A) _ (by omega : u ≤ t)

/-- A fixed number `N` of episodes, independent skills, practice never makes a skill worse: in every world the loss, a mean given the type of the skill, does not rise. The rule of least price with discount `N / (N + 1)` loses at most
`1 + (1 + 1/N) ^ (N - 1)` times what any agent loses, the Bayes optimum for `N` included, however many skills there are. Loss is measured against the best pay of the world. -/
theorem practice_const (hB : 0 ≤ B) (hA : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e) (hN : 0 < N) {r : List (I × O) → I}
    (hr : Cheapest A (N / (N + 1)) r) (σ : List (I × O) → I) :
    shortfall A r N ≤ (1 + (1 + 1 / (N : ℝ)) ^ (N - 1)) * shortfall A σ N := by
  have : Nonempty I := ⟨σ []⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set β : ℝ := N / (N + 1) with hβ
  have h0 : 0 < β := by positivity
  have h1 : β < 1 := by rw [hβ, div_lt_one (by positivity)]; linarith
  have hb : 1 / (1 - β) = N + 1 := by rw [hβ]; field_simp; ring
  set F := ∫ ω, floor A ω ∂prior A with hF
  have hr0 : ∀ t, 0 ≤ lossAt A r t - F := fun t => sub_nonneg.2 (floor_le_lossAt r t)
  have hs0 : ∀ t, 0 ≤ lossAt A σ t - F := fun t => sub_nonneg.2 (floor_le_lossAt σ t)
  have hgeo : ∀ n, ∑ t ∈ Finset.range n, β ^ t ≤ 1 / (1 - β) := fun n => by
    rw [one_div, ← tsum_geometric_of_lt_one h0.le h1]
    exact (summable_geometric_of_lt_one h0.le h1).sum_le_tsum _ fun t _ => pow_nonneg h0.le t
  have key : ∀ u < N, β ^ (N - 1) * shortfall A r N ≤ shortfall A σ N + β ^ N / (1 - β) * (lossAt A σ u - F) := by
    intro u hu
    have h2 : Tendsto (fun n => shortfall A σ N + β ^ N / (1 - β) * (lossAt A σ u - F) + β ^ (N + n) * (Fintype.card I * (B / (1 - β)))) atTop
        (𝓝 (shortfall A σ N + β ^ N / (1 - β) * (lossAt A σ u - F))) := by
      have h3 : Tendsto (fun n => β ^ (N + n)) atTop (𝓝 0) := by
        simpa [pow_add] using (tendsto_pow_atTop_nhds_zero_of_lt_one h0.le h1).const_mul (β ^ N)
      simpa using (h3.mul_const ((Fintype.card I : ℝ) * (B / (1 - β)))).const_add (shortfall A σ N + β ^ N / (1 - β) * (lossAt A σ u - F))
    refine ge_of_tendsto' h2 fun n => ?_
    have h3 := cheapest_le h0.le h1 hB hr (goOn (σ []) σ N u) (N + n)
    have h4 : β ^ (N - 1) * shortfall A r N ≤ ∑ t ∈ Finset.range (N + n), β ^ t * (lossAt A r t - F) := by
      rw [Finset.sum_range_add, shortfall, Finset.mul_sum]
      refine le_add_of_le_of_nonneg (Finset.sum_le_sum fun t ht => mul_le_mul_of_nonneg_right ?_ (hr0 t))
        (Finset.sum_nonneg fun t _ => mul_nonneg (pow_nonneg h0.le _) (hr0 _))
      exact pow_le_pow_of_le_one h0.le h1.le (by have := Finset.mem_range.1 ht; omega)
    have h5 : ∑ t ∈ Finset.range (N + n), β ^ t * (lossAt A (goOn (σ []) σ N u) t - F) ≤ shortfall A σ N + β ^ N / (1 - β) * (lossAt A σ u - F) := by
      rw [Finset.sum_range_add]
      refine add_le_add (Finset.sum_le_sum fun t ht => ?_) ?_
      · have h6 := goOn_loss (i0 := σ []) (σ := σ) hA hu t
        rw [ite_eq_left (Finset.mem_range.1 ht)] at h6
        calc _ ≤ β ^ t * (lossAt A σ t - F) := mul_le_mul_of_nonneg_left (by linarith) (pow_nonneg h0.le t)
          _ ≤ _ := mul_le_of_le_one_left (hs0 t) (pow_le_one₀ h0.le h1.le)
      · calc _ ≤ ∑ t ∈ Finset.range n, β ^ N * (lossAt A σ u - F) * β ^ t := Finset.sum_le_sum fun t _ => by
              have h6 := goOn_loss (i0 := σ []) (σ := σ) hA hu (N + t)
              rw [ite_eq_right (by omega)] at h6
              rw [pow_add]
              have := mul_le_mul_of_nonneg_left (sub_le_sub_right h6 F) (mul_nonneg (pow_nonneg h0.le N) (pow_nonneg h0.le t))
              linarith
          _ = β ^ N * (lossAt A σ u - F) * ∑ t ∈ Finset.range n, β ^ t := by rw [Finset.mul_sum]
          _ ≤ β ^ N * (lossAt A σ u - F) * (1 / (1 - β)) := mul_le_mul_of_nonneg_left (hgeo n) (mul_nonneg (pow_nonneg h0.le N) (hs0 u))
          _ = _ := by ring
    simp only [mul_sub, Finset.sum_sub_distrib] at h4 h5
    simp only [mul_sub]
    linarith
  have h2 := Finset.sum_le_sum fun u (hu : u ∈ Finset.range N) => key u (Finset.mem_range.1 hu)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum _ (fun u => lossAt A σ u - F)] at h2
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h2
  change _ ≤ (N : ℝ) * shortfall A σ N + β ^ N / (1 - β) * shortfall A σ N at h2
  have h3 : β ^ N / (1 - β) = N * β ^ (N - 1) := by
    rw [div_eq_mul_one_div, hb]
    obtain ⟨m, rfl⟩ : ∃ m, N = m + 1 := ⟨N - 1, by omega⟩
    rw [Nat.add_sub_cancel, pow_succ, hβ]; field_simp
  rw [h3] at h2
  have hp : 0 < β ^ (N - 1) := pow_pos h0 _
  have h4 : β ^ (N - 1) * shortfall A r N ≤ (1 + β ^ (N - 1)) * shortfall A σ N := by
    refine le_of_mul_le_mul_left ?_ hN'; nlinarith
  have h5 : (1 + 1 / (N : ℝ)) ^ (N - 1) * β ^ (N - 1) = 1 := by
    rw [← mul_pow, hβ, show (1 + 1 / (N : ℝ)) * (N / (N + 1)) = 1 by field_simp, one_pow]
  refine le_of_mul_le_mul_left ?_ hp
  calc _ ≤ _ := h4
    _ = β ^ (N - 1) * shortfall A σ N + (1 + 1 / (N : ℝ)) ^ (N - 1) * β ^ (N - 1) * shortfall A σ N := by rw [h5]; ring
    _ = _ := by ring

/-- The factor is below `1 + e < 3.72`. -/
theorem practice_const_exp (hB : 0 ≤ B) (hA : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e) (hN : 0 < N) {r : List (I × O) → I}
    (hr : Cheapest A (N / (N + 1)) r) (σ : List (I × O) → I) : shortfall A r N ≤ (1 + Real.exp 1) * shortfall A σ N := by
  have : Nonempty I := ⟨σ []⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  refine (practice_const hB hA hN hr σ).trans (mul_le_mul_of_nonneg_right (add_le_add le_rfl ?_)
    (Finset.sum_nonneg fun t _ => sub_nonneg.2 (floor_le_lossAt σ t)))
  calc (1 + 1 / (N : ℝ)) ^ (N - 1) ≤ (1 + 1 / (N : ℝ)) ^ N := pow_le_pow_right₀ (by linarith [one_div_pos.2 hN']) (Nat.sub_le _ _)
    _ ≤ Real.exp (1 / N) ^ N := pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (1 / (N : ℝ))]) _
    _ = Real.exp 1 := by rw [← Real.exp_natCast_mul]; congr 1; field_simp

end Life


/-! ### Examples -/

section Examples

lemma mean_one {I O : Type*} [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ}
    (A : ∀ i, Skill (E i) O B) (i : I) {f : E i → ℝ} (hf : Nice f) : ∫ ω, f (ω i) ∂prior A = ∫ e, f e ∂(A i).law := by
  have h := box_integral (A := A) [] i hf
  have h2 : (Set.pi Set.univ fun j => (A j).at_ (about j ([] : List (I × O)))) = Set.univ := by ext; simp [about, Skill.at_]
  rw [h2] at h
  simpa [about, Skill.avg, Skill.at_] using h

/-- A skill known in full: practice costs 1 until it has been done `M` times and is free from then on. -/
noncomputable def investment (M : ℕ) : Skill Unit Unit 1 where
  law := Measure.dirac ()
  prob := inferInstance
  out _ _ := ()
  loss k _ := if k < M then 1 else 0
  out_meas _ := measurable_const
  loss_meas _ := measurable_const
  loss_nonneg k _ := by split_ifs <;> norm_num
  loss_le k _ := by split_ifs <;> norm_num

lemma investment_mono (M k : ℕ) (e : Unit) : (investment M).loss (k + 1) e ≤ (investment M).loss k e := by
  simp only [investment]; split_ifs <;> first | (exfalso; omega) | norm_num

lemma investment_stretch (M : ℕ) (β : ℝ) (f : ℕ → Unit → ℝ) : ∀ n h, Skill.stretch (investment M) β f (fun _ _ => True) n h =
    ∑ t ∈ Finset.range n, β ^ t * f (h.length + t) ()
  | 0, h => by simp [Skill.stretch]
  | n + 1, h => by
    have h1 : ∀ h, (investment M).at_ h = Set.univ := by
      intro h; induction h with
      | nil => rfl
      | cons o h ih => rw [Skill.at_, ih]; ext; simp
    rw [Skill.stretch, Skill.avg, h1]
    simp only [ite_true, investment_stretch M β f n, List.length_cons]
    rw [Finset.sum_range_succ', Finset.mul_sum]
    simp [investment]
    rw [add_comm]
    refine congrArg (· + _) (Finset.sum_congr rfl fun t _ => ?_)
    rw [pow_succ, show h.length + 1 + t = h.length + (t + 1) by omega]; ring

/-- At the start its next practice loses 1, but its price is at most `1 - β ^ M`: near 0 when the life is much longer than the practice. The same bound holds after any history. -/
theorem investment_price {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (M : ℕ) (h : List Unit) : (investment M).price β h ≤ 1 - β ^ M := by
  have hb : 0 < 1 - β := by linarith
  have hp := (Skill.price_mem (A := investment M) h0 h1 zero_le_one h).1
  have h2 : ∀ n, (investment M).price β h * ∑ t ∈ Finset.range (M + n), β ^ t ≤ ∑ t ∈ Finset.range M, β ^ t := by
    intro n
    have h3 := Skill.price_mul_le (A := investment M) h0 h1 zero_le_one (fun _ _ => True) (M + n) h
    rw [investment_stretch, investment_stretch, Finset.sum_range_add (fun t => β ^ t * (investment M).loss _ _)] at h3
    have h4 : ∑ t ∈ Finset.range n, β ^ (M + t) * (investment M).loss (h.length + (M + t)) () = 0 :=
      Finset.sum_eq_zero fun t _ => by simp only [investment]; rw [ite_eq_right (by omega), mul_zero]
    rw [h4, add_zero] at h3
    refine (le_of_eq (by simp)).trans (h3.trans (Finset.sum_le_sum fun t _ => ?_))
    exact mul_le_of_le_one_right (pow_nonneg h0 t) ((investment M).loss_le _ _)
  have h3 : Tendsto (fun n => (investment M).price β h * ∑ t ∈ Finset.range (M + n), β ^ t) atTop (𝓝 ((investment M).price β h * (1 - β)⁻¹)) := by
    refine Tendsto.const_mul _ ?_
    have := (hasSum_geometric_of_lt_one h0 h1).tendsto_sum_nat
    simpa only [add_comm M] using (tendsto_add_atTop_iff_nat M).2 this
  have h4 := le_of_tendsto' h3 h2
  rw [geom_sum_eq h1.ne, ← div_eq_mul_inv, ← neg_div_neg_eq (β ^ M - 1), neg_sub, neg_sub, div_le_div_iff_of_pos_right hb] at h4
  exact h4

/-- A skill that always loses `s`. -/
noncomputable def flat (s : ℝ) (h0 : 0 ≤ s) (h1 : s ≤ 1) : Skill Unit Unit 1 where
  law := Measure.dirac ()
  prob := inferInstance
  out _ _ := ()
  loss _ _ := s
  out_meas _ := measurable_const
  loss_meas _ := measurable_const
  loss_nonneg _ _ := h0
  loss_le _ _ := h1

lemma flat_price {s : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1) (β : ℝ) (h : List Unit) : s ≤ (flat s hs0 hs1).price β h := by
  have key : ∀ n h, (flat s hs0 hs1).least β n s h = 0 := by
    intro n; induction n with
    | zero => intro h; rfl
    | succ n ih =>
      intro h; rw [Skill.least, Skill.next]
      have : (fun e => (flat s hs0 hs1).loss h.length e - s + β * (flat s hs0 hs1).least β n s ((flat s hs0 hs1).out h.length e :: h)) = fun _ => 0 := by
        funext e; rw [ih]; simp [flat]
      rw [this]; simp [Skill.avg]
  refine le_csSup ⟨1, fun _ hx => hx.2.1⟩ ⟨hs0, hs1, ?_⟩
  rw [Skill.debt]; simp only [key]; exact ciInf_const

/-- When practice takes the whole life the rule may earn nothing. For every `N`: a skill free after `N` practices against one that always loses `1 - (N / (N + 1)) ^ N`. A rule of least price
practises the first throughout and loses 1 in every episode, which is all there is; the agent that takes the second earns `(N / (N + 1)) ^ N ≥ 1 / e` per episode. The bound of `practice_const` holds. -/
theorem no_pay (N : ℕ) (hN : 0 < N) : ∃ A : Bool → Skill Unit Unit 1, (∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e) ∧
    ∃ r, Cheapest A (N / (N + 1)) r ∧ (∀ t < N, lossAt A r t = 1) ∧ (∀ t, lossAt A (fun _ => false) t = 1 - ((N : ℝ) / (N + 1)) ^ N) ∧
      shortfall A r N * (1 - ((N : ℝ) / (N + 1)) ^ N) = shortfall A (fun _ => false) N ∧ 0 < shortfall A (fun _ => false) N := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set β : ℝ := N / (N + 1) with hβ
  have h0 : 0 < β := by positivity
  have h1 : β < 1 := by rw [hβ, div_lt_one (by positivity)]; linarith
  have hpow : β ^ N ≤ 1 := pow_le_one₀ h0.le h1.le
  have hpow' : β ^ N < 1 := pow_lt_one₀ h0.le h1 hN.ne'
  have hpos := pow_pos h0 N
  set A : Bool → Skill Unit Unit 1 := fun i => if i then investment N else flat (1 - β ^ N) (by linarith) (by linarith) with hA
  have hcount : ∀ ω t, tries true (hist (shows A) (fun _ => true) ω t) = t := by
    intro ω t; induction t with
    | zero => rfl
    | succ t ih => rw [tries_step, ih]; simp
  have hF : ∫ ω, floor A ω ∂prior A = 0 := by
    have h2 : ∀ ω, floor A ω = 0 := fun ω => le_antisymm ((floor_le (A := A) ω true N).trans (by change (if N < N then (1:ℝ) else 0) ≤ 0; simp))
      (le_ciInf fun p => (A _).loss_nonneg _ _)
    simp [h2]
  have hr : ∀ t < N, lossAt A (fun _ => true) t = 1 := by
    intro t ht
    have h2 : ∀ ω, paid (shows A) (loses A) (fun _ => true) ω t = 1 := by
      intro ω; rw [paid, hcount]; change (if t < N then (1:ℝ) else 0) = 1; simp [ht]
    rw [lossAt]; simp_rw [h2]; simp
  have hs : ∀ t, lossAt A (fun _ => false) t = 1 - β ^ N := by
    intro t
    have h2 : ∀ ω, paid (shows A) (loses A) (fun _ => false) ω t = 1 - β ^ N := fun ω => rfl
    rw [lossAt]; simp_rw [h2]; simp
  have e1 : shortfall A (fun _ => true) N = N := by
    rw [shortfall, hF, Finset.sum_congr rfl fun t ht => by rw [hr t (Finset.mem_range.1 ht), sub_zero]]; simp
  have e2 : shortfall A (fun _ => false) N = N * (1 - β ^ N) := by rw [shortfall, hF]; simp [hs]; ring
  have hmono : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e := by
    intro i k e
    cases i
    · exact le_rfl
    · exact investment_mono N k e
  refine ⟨A, hmono, fun _ => true, fun H j => ?_, hr, hs, by rw [e1, e2], by rw [e2]; exact mul_pos hN' (by linarith)⟩
  cases j
  · exact (investment_price h0.le h1 N _).trans (flat_price _ _ β _)
  · exact le_rfl

lemma invest_price_ge {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) : 1 - β ≤ (investment 1).price β [] := by
  have hb : 0 < 1 - β := by linarith
  have h2 : ∀ (h : List Unit), (investment 1).at_ h = Set.univ := by
    intro h; induction h with
    | nil => rfl
    | cons o h ih => rw [Skill.at_, ih]; ext; simp
  refine le_csSup ⟨1, fun _ hx => hx.2.1⟩ ⟨hb.le, by linarith, ?_⟩
  have key : ∀ n, (investment 1).least β n (1 - β) [] = 0 := by
    intro n; cases n with
    | zero => rfl
    | succ n =>
      rw [Skill.least, Skill.next, Skill.avg, h2]
      have h4 := (Skill.least_bound (A := investment 1) h0 h1 hb.le n [()]).1
      rw [div_self hb.ne'] at h4
      have h5 : ((investment 1).loss 0 () : ℝ) = 1 := by simp [investment]
      have h6 := mul_le_mul_of_nonneg_left h4 h0
      have h7 : (investment 1).law = Measure.dirac () := rfl
      rw [h7]
      simp only [Measure.restrict_univ, integral_dirac, List.length_nil]
      have h8 : (investment 1).out 0 () = () := rfl
      rw [h8, h5]
      refine min_eq_left ?_
      simp only [measureReal_def, measure_univ, ENNReal.toReal_one, inv_one, one_mul]
      linarith
  rw [Skill.debt]; simp only [key]; exact ciInf_const

/-- The constant of `practice_const` is at least 2 for every `N`: a skill free after one practice against one that always loses `1 / (N + 1)`. Their prices are equal; the rule of least price
that takes the second `N - 1` times and practises the first in the last episode loses exactly twice what the agent loses that takes the second throughout. -/
theorem at_least_two (N : ℕ) (hN : 0 < N) : ∃ A : Bool → Skill Unit Unit 1, (∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e) ∧
    ∃ r, Cheapest A (N / (N + 1)) r ∧ 0 < shortfall A (fun _ => false) N ∧ shortfall A r N = 2 * shortfall A (fun _ => false) N := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set β : ℝ := N / (N + 1) with hβ
  have h0 : 0 < β := by positivity
  have h1 : β < 1 := by rw [hβ, div_lt_one (by positivity)]; linarith
  set A : Bool → Skill Unit Unit 1 := fun i => if i then investment 1 else flat (1 - β) (by linarith) (by linarith) with hA
  obtain ⟨r0, hr0⟩ := cheapest_exists A β
  have flat_le : ∀ h : List Unit, (flat (1 - β) (by linarith) (by linarith)).price β h ≤ 1 - β := by
    intro h
    have h2 : ∀ h, (flat (1 - β) (by linarith) (by linarith)).at_ h = Set.univ := by
      intro h; induction h with
      | nil => rfl
      | cons o h ih => rw [Skill.at_, ih]; ext; simp
    have h3 := Skill.price_mul_le (A := flat (1 - β) (by linarith) (by linarith)) h0.le h1 zero_le_one (fun _ _ => False) 1 h
    simp only [Skill.stretch, Skill.avg, h2, ite_false, mul_zero, add_zero] at h3
    have h4 : (flat (1 - β) (by linarith) (by linarith)).law = Measure.dirac () := rfl
    have h5 : ∀ k e, (flat (1 - β) (by linarith) (by linarith)).loss k e = 1 - β := fun _ _ => rfl
    simp only [h4, h5] at h3
    simpa using h3
  set r : List (Bool × Unit) → Bool := fun H => if about true H = [] then decide (N ≤ H.length + 1) else r0 H with hr
  have hcheap : Cheapest A β r := by
    intro H j
    by_cases h : about true H = []
    · have e1 : r H = decide (N ≤ H.length + 1) := by simp [hr, h]
      have hup : (A (r H)).price β (about (r H) H) ≤ 1 - β := by
        cases hh : r H
        · exact flat_le _
        · rw [h]; exact (investment_price h0.le h1 1 []).trans (by rw [pow_one])
      refine hup.trans ?_
      cases j
      · exact flat_price _ _ β _
      · rw [h]; exact invest_price_ge h0.le h1
    · have e1 : r H = r0 H := by simp [hr, h]
      rw [e1]; exact hr0 H j
  have hrn : ∀ H, about true H = [] → r H = decide (N ≤ H.length + 1) := fun H h => ite_eq_left h
  clear_value r
  have hnone : ∀ ω t, t < N → about true (hist (shows A) r ω t) = [] := by
    intro ω t; induction t with
    | zero => intro _; rfl
    | succ t ih =>
      intro ht
      have h2 := ih (by omega)
      have h3 : r (hist (shows A) r ω t) = false := by
        rw [hrn _ h2, hist_length]; exact decide_eq_false (by omega)
      rw [hist, h3, about_other (by decide), h2]
  have hloss : ∀ t < N, lossAt A r t = if t + 1 = N then 1 else 1 - β := by
    intro t ht
    have h2 : ∀ ω, paid (shows A) (loses A) r ω t = if t + 1 = N then 1 else 1 - β := by
      intro ω
      have h3 := hnone ω t ht
      have h4 : r (hist (shows A) r ω t) = decide (N ≤ t + 1) := by rw [hrn _ h3, hist_length]
      have h5 : tries true (hist (shows A) r ω t) = 0 := by rw [← about_length, h3]; rfl
      rw [paid, h4]
      split_ifs with h6
      · rw [decide_eq_true (by omega), h5]; change (if 0 < 1 then (1:ℝ) else 0) = 1; simp
      · rw [decide_eq_false (by omega)]; rfl
    rw [lossAt]; simp_rw [h2]; simp
  have hs : ∀ t, lossAt A (fun _ => false) t = 1 - β := by
    intro t
    have h2 : ∀ ω, paid (shows A) (loses A) (fun _ => false) ω t = 1 - β := fun ω => rfl
    rw [lossAt]; simp_rw [h2]; simp
  have hF : ∫ ω, floor A ω ∂prior A = 0 := by
    have h2 : ∀ ω, floor A ω = 0 := fun ω => le_antisymm ((floor_le (A := A) ω true 1).trans (by change (if 1 < 1 then (1:ℝ) else 0) ≤ 0; simp))
      (le_ciInf fun p => (A _).loss_nonneg _ _)
    simp [h2]
  have e2 : shortfall A (fun _ => false) N = N * (1 - β) := by rw [shortfall, hF]; simp [hs]; ring
  have e1 : shortfall A r N = (N - 1) * (1 - β) + 1 := by
    obtain ⟨m, rfl⟩ : ∃ m, N = m + 1 := ⟨N - 1, by omega⟩
    rw [shortfall, hF, Finset.sum_range_succ, hloss m (by omega), Finset.sum_congr rfl fun t ht => by
      rw [hloss t (by have := Finset.mem_range.1 ht; omega), ite_eq_right (by have := Finset.mem_range.1 ht; omega)]]
    simp; ring
  have e3 : 1 - β = 1 / (N + 1) := by rw [hβ]; field_simp; ring
  have hmono : ∀ i k e, (A i).loss (k + 1) e ≤ (A i).loss k e := by
    intro i k e
    cases i
    · exact le_rfl
    · exact investment_mono 1 k e
  refine ⟨A, hmono, r, hcheap, by rw [e2]; exact mul_pos hN' (by linarith), ?_⟩
  rw [e1, e2, e3]; field_simp; ring

/-- One of two courses, each with chance 1/2: loss `a` for ever or loss `b` for ever. The first practice shows which. -/
noncomputable def gamble (B a b : ℝ) (ha : 0 ≤ a ∧ a ≤ B) (hb : 0 ≤ b ∧ b ≤ B) : Skill Bool Bool B where
  law := (2⁻¹ : ℝ≥0∞) • Measure.dirac true + (2⁻¹ : ℝ≥0∞) • Measure.dirac false
  prob := ⟨by simp [ENNReal.inv_two_add_inv_two]⟩
  out _ e := e
  loss _ e := if e then a else b
  out_meas _ := measurable_id
  loss_meas _ := measurable_of_countable _
  loss_nonneg _ e := by cases e <;> simp [ha, hb]
  loss_le _ e := by cases e <;> simp [ha, hb]

/-- Pay lost in one episode by drawing a world `ω'` from the belief and practising the skill that is best there. -/
noncomputable def drawnLoss {I O : Type*} [Fintype I] [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ}
    (A : ∀ i, Skill (E i) O B) (best : (∀ i, E i) → I) : ℝ := ∫ ω', lossAt A (fun _ => best ω') 0 ∂prior A - ∫ ω, floor A ω ∂prior A

/-- In one episode Thompson sampling has no fixed factor for pay lost, though it has the factor 2 for mistakes: two independent skills that never change. The bound `B` on the loss grows with `ρ`. -/
theorem drawn_unbounded (ρ : ℝ) : ∃ (B : ℝ) (A : Bool → Skill Bool Bool B), (∀ i k e, (A i).loss (k + 1) e = (A i).loss k e) ∧
    0 < shortfall A (fun _ => false) 1 ∧ ∀ best : (Bool → Bool) → Bool, (∀ ω i k, loses A (best ω) k ω ≤ loses A i k ω) →
      ρ * shortfall A (fun _ => false) 1 < drawnLoss A best := by
  set X : ℝ := 2 + 2 * |ρ| with hX
  have hX2 : 2 ≤ X := by rw [hX]; linarith [abs_nonneg ρ]
  set A : Bool → Skill Bool Bool X := fun i => if i then gamble X 0 X ⟨le_rfl, by linarith⟩ ⟨by linarith, le_rfl⟩
    else gamble X 1 1 ⟨by norm_num, by linarith⟩ ⟨by norm_num, by linarith⟩ with hA
  have hint : ∀ (i : Bool) (f : Bool → ℝ), ∫ ω, f (ω i) ∂prior A = (f true + f false) / 2 := by
    intro i f
    have hf : Nice f := ⟨measurable_of_countable _, |f true| + |f false|, fun e => by cases e <;> simp⟩
    rw [mean_one A i hf]
    have : (A i).law = (2⁻¹ : ℝ≥0∞) • Measure.dirac true + (2⁻¹ : ℝ≥0∞) • Measure.dirac false := by cases i <;> rfl
    rw [this, integral_add_measure (hf.int.smul_measure (by simp)) (hf.int.smul_measure (by simp)), integral_smul_measure, integral_smul_measure, integral_dirac, integral_dirac]
    simp; ring
  have hl : ∀ k ω, loses A true k ω = (if ω true then 0 else X) ∧ loses A false k ω = 1 := by
    intro k ω; constructor
    · rfl
    · change (if ω false then (1 : ℝ) else 1) = 1; simp
  have hfl : ∀ ω, floor A ω = if ω true then 0 else 1 := by
    intro ω
    refine le_antisymm ?_ (le_ciInf fun p => ?_)
    · split_ifs with h
      · simpa [(hl 0 ω).1, h] using floor_le (A := A) ω true 0
      · simpa [(hl 0 ω).2] using floor_le (A := A) ω false 0
    · obtain ⟨i, k⟩ := p
      cases i
      · rw [(hl k ω).2]; split_ifs <;> norm_num
      · rw [(hl k ω).1]; split_ifs; · exact le_rfl
        · linarith
  have hF : ∫ ω, floor A ω ∂prior A = 1 / 2 := by
    simp_rw [hfl]; rw [hint true fun b => if b then 0 else 1]; simp
  have hs : lossAt A (fun _ => false) 0 = 1 := by
    have : ∀ ω, paid (shows A) (loses A) (fun _ => false) ω 0 = 1 := fun ω => (hl _ ω).2
    rw [lossAt]; simp_rw [this]; simp
  have hc : lossAt A (fun _ => true) 0 = X / 2 := by
    have : ∀ ω, paid (shows A) (loses A) (fun _ => true) ω 0 = if ω true then 0 else X := fun ω => (hl _ ω).1
    rw [lossAt]; simp_rw [this]; rw [hint true fun b => if b then 0 else X]; simp
  have hsf : shortfall A (fun _ => false) 1 = 1 / 2 := by rw [shortfall, Finset.sum_range_one, hs, hF]; norm_num
  refine ⟨X, A, fun i k e => by cases i <;> rfl, by rw [hsf]; norm_num, fun best hbest => ?_⟩
  have hb : ∀ ω, best ω = ω true := by
    intro ω
    cases h : ω true <;> cases h2 : best ω <;> try rfl
    · have := hbest ω false 0; rw [h2, (hl 0 ω).1, (hl 0 ω).2, h] at this; simp at this; linarith
    · have := hbest ω true 0; rw [h2, (hl 0 ω).1, (hl 0 ω).2, h] at this; simp at this; linarith
  rw [drawnLoss, hF, hsf]
  simp_rw [hb]
  rw [hint true fun b => lossAt A (fun _ => b) 0, hs, hc]
  linarith [le_abs_self ρ]

end Examples

end Practice
end Bamdp

#print axioms Bamdp.Practice.balanced_exists
#print axioms Bamdp.Practice.practice_ratio
#print axioms Bamdp.Practice.practice_ratio_lots
#print axioms Bamdp.Practice.risk_eq
#print axioms Bamdp.Practice.forecast_needed
#print axioms Bamdp.Practice.Skill.price_mul_le
#print axioms Bamdp.Practice.Skill.price_tight
#print axioms Bamdp.Practice.Skill.price_isGLB
#print axioms Bamdp.Practice.cheapest_exists
#print axioms Bamdp.Practice.cheapest_le
#print axioms Bamdp.Practice.cheapest_optimal
#print axioms Bamdp.Practice.practice_const
#print axioms Bamdp.Practice.practice_const_exp
#print axioms Bamdp.Practice.investment_price
#print axioms Bamdp.Practice.no_pay
#print axioms Bamdp.Practice.at_least_two
#print axioms Bamdp.Practice.drawn_unbounded
