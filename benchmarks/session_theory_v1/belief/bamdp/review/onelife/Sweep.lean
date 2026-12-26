import BamdpFewDraws

/-!
`needed` and `few_draws_pay` are met with equality. `K = k + 1` things, one of them good, all equally likely. Practising it pays 1 per act from the `τ`-th practice on, and nothing else pays or shows anything. The policy goes through the list, `τ` acts each, and stays where it was paid.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace Sweep
open FewDraws
variable (k τ : ℕ)

abbrev K := Fin (k + 1)
abbrev Pa := Past Unit (K k) Bool

lemma disc : ∀ t, Countable (Pa k t) ∧ DiscreteMeasurableSpace (Pa k t)
  | 0 => ⟨inferInstanceAs (Countable Unit), inferInstanceAs (DiscreteMeasurableSpace Unit)⟩
  | t + 1 => by
    obtain ⟨h1, h2⟩ := disc t
    exact ⟨inferInstanceAs (Countable (Pa k t × (K k × Bool))), inferInstanceAs (DiscreteMeasurableSpace (Pa k t × (K k × Bool)))⟩

instance (t : ℕ) : Countable (Pa k t) := (disc k t).1
instance (t : ℕ) : DiscreteMeasurableSpace (Pa k t) := (disc k t).2

/-- Which thing is practised: the act itself. -/
def kind (t : ℕ) (y : Pa k t × K k) : K k := y.2

/-- Stay where it was paid, else go on in the list. -/
def pick : ∀ t, Pa k t → K k
  | 0, _ => 0
  | t + 1, h => if h.2.2 = true then h.2.1 else Fin.ofNat (k + 1) ((t + 1) / τ)

noncomputable def pol : Policy Unit (K k) Bool := fun t => Kernel.deterministic (pick k τ t) (measurable_of_countable _)

/-- The good thing, for the `τ`-th time or later. -/
def Rr (t : ℕ) : Set ((K k × Pa k t) × K k) := {y | y.2 = y.1.1 ∧ τ ≤ (seq (kind k) t y.1.2).count y.2 + 1}

open Classical in
noncomputable def tell (t : ℕ) (y : (K k × Pa k t) × K k) : Bool := decide (y ∈ Rr k τ t)

noncomputable def world : World (K k) Unit (K k) Bool := fun t => Kernel.deterministic (tell k τ t) (measurable_of_countable _)

noncomputable def even : Measure (K k) := ((k + 1 : ℕ) : ℝ≥0∞)⁻¹ • Measure.count

instance : IsProbabilityMeasure (even k) := ⟨by
  rw [even, smul_apply, Measure.count_univ]
  simp only [ENat.card_eq_coe_fintype_card, Fintype.card_fin, smul_eq_mul]
  exact ENNReal.inv_mul_cancel (by simp) (by simp)⟩

noncomputable def start : Kernel Unit (K k) := Kernel.const _ (even k)
instance : IsMarkovKernel (start k) := by unfold start; infer_instance

open Classical in
/-- Pay: 1 per act of the good thing from the `τ`-th on. It is what is seen. -/
noncomputable def pays (t : ℕ) (x : K k × Pa k (t + 1)) : ℝ≥0∞ := if ((x.1, x.2.1), x.2.2.1) ∈ Rr k τ t then 1 else 0

/-- What is done at `t` in the world `θ`, and the past that comes of it. -/
def does (θ : K k) (t : ℕ) : K k := if (θ + 1) * τ ≤ t then θ else Fin.ofNat (k + 1) (t / τ)
def hist (θ : K k) : ∀ t, Pa k t
  | 0 => ()
  | t + 1 => (hist θ t, (does k τ θ t, decide ((θ + 1) * τ ≤ t + 1)))

variable {k τ}

lemma does_eq (hτ : 0 < τ) (θ : K k) (t : ℕ) : does k τ θ t = θ ↔ (θ : ℕ) * τ ≤ t := by
  unfold does
  have e : ((θ : ℕ) + 1) * τ = θ * τ + τ := by ring
  split_ifs with h
  · simp; omega
  · have h1 : t / τ < θ + 1 := (Nat.div_lt_iff_lt_mul hτ).2 (not_le.1 h)
    have h2 : t / τ < k + 1 := h1.trans_le θ.2
    rw [Fin.ext_iff, Fin.val_ofNat, Nat.mod_eq_of_lt h2, ← Nat.le_div_iff_mul_le hτ]; omega

lemma times (hτ : 0 < τ) (θ : K k) : ∀ t, (seq (kind k) t (hist k τ θ t)).count θ = t - θ * τ
  | 0 => by simp [seq]
  | t + 1 => by
    have h := does_eq hτ θ t
    change (does k τ θ t :: seq (kind k) t (hist k τ θ t)).count θ = _
    rw [List.count_cons, times hτ θ t]
    by_cases h1 : (θ : ℕ) * τ ≤ t
    · rw [h.2 h1]; simp; omega
    · have : (does k τ θ t == θ) = false := by simpa using fun h2 => h1 (h.1 h2)
      rw [this]; simp; omega

lemma in_R (hτ : 0 < τ) (θ : K k) (t : ℕ) : ((θ, hist k τ θ t), does k τ θ t) ∈ Rr k τ t ↔ ((θ : ℕ) + 1) * τ ≤ t + 1 := by
  have h := does_eq hτ θ t
  have e : ((θ : ℕ) + 1) * τ = θ * τ + τ := by ring
  change does k τ θ t = θ ∧ τ ≤ (seq (kind k) t (hist k τ θ t)).count (does k τ θ t) + 1 ↔ _
  constructor
  · rintro ⟨h1, h2⟩; rw [h1, times hτ] at h2; have := h.1 h1; omega
  · intro h1; have h2 := h.2 (by omega); rw [h2, times hτ]; exact ⟨rfl, by omega⟩

lemma picks (hτ : 0 < τ) (θ : K k) : ∀ t, pick k τ t (hist k τ θ t) = does k τ θ t
  | 0 => by have : ¬ ((θ : ℕ) + 1) * τ ≤ 0 := not_le.2 (Nat.mul_pos (Nat.succ_pos _) hτ)
            simp [pick, does, this]
  | t + 1 => by
    change (if decide (((θ : ℕ) + 1) * τ ≤ t + 1) = true then does k τ θ t else Fin.ofNat (k + 1) ((t + 1) / τ)) = _
    by_cases h : ((θ : ℕ) + 1) * τ ≤ t + 1
    · have e : ((θ : ℕ) + 1) * τ = θ * τ + τ := by ring
      rw [ite_eq_left (by simpa using h), (does_eq hτ θ t).2 (by omega), (does_eq hτ θ (t + 1)).2 (by omega)]
    · rw [ite_eq_right (by simpa using h), does, ite_eq_right h]

/-- The life, exactly. -/
lemma lives (hτ : 0 < τ) : ∀ t (f : K k × Pa k t → ℝ≥0∞), ∫⁻ x, f x ∂life (known (Measure.dirac ()) (start k)) (world k τ) (pol k τ) t = ((k + 1 : ℕ) : ℝ≥0∞)⁻¹ * ∑ θ, f (θ, hist k τ θ t)
  | 0, f => by
    change ∫⁻ x, f x ∂known (Measure.dirac ()) (start k) = _
    rw [lint_known (measurable_of_countable _), lintegral_dirac, start, Kernel.const_apply, even, lintegral_smul_measure, lintegral_count, tsum_fintype]; rfl
  | t + 1, f => by
    have : ∀ t, IsMarkovKernel (pol k τ t) := fun t => by unfold pol; infer_instance
    have : ∀ t, IsMarkovKernel (world k τ t) := fun t => by unfold world; infer_instance
    have : IsProbabilityMeasure (Measure.dirac () : Measure Unit) := inferInstance
    rw [lint_succ t (measurable_of_countable _), lives hτ t]
    refine congrArg _ (Finset.sum_congr rfl fun θ _ => ?_)
    rw [pol, Kernel.deterministic_apply, lintegral_dirac, picks hτ, world, Kernel.deterministic_apply, lintegral_dirac]
    have : tell k τ t ((θ, hist k τ θ t), does k τ θ t) = decide (((θ : ℕ) + 1) * τ ≤ t + 1) := by rw [tell]; exact decide_eq_decide.2 (in_R hτ θ t)
    rw [this]; rfl

lemma count_lt (n : ℕ) : (∑ θ : K k, if (θ : ℕ) + 1 ≤ n then (1 : ℝ≥0∞) else 0) = (min (k + 1) n : ℕ) := by
  rw [Fin.sum_univ_eq_sum_range (fun i => if i + 1 ≤ n then (1 : ℝ≥0∞) else 0) (k + 1), Finset.sum_boole]
  have : (Finset.range (k + 1)).filter (fun i => i + 1 ≤ n) = Finset.range (min (k + 1) n) := by ext i; simp
  rw [this, Finset.card_range]

/-- **The bound is met.** All that `needed` asks for holds, with `u = 0`, `G = 1` and `P = 1 / K`, and this one policy, which sees only its past, is paid `∑ min (K, (t + 1) / τ) / K`: while `N ≤ K τ`, to the last act what `few_draws_pay` allows. -/
theorem met (hτ : 0 < τ) :
    (∀ t, MeasurableSet (Rr k τ t)) ∧
    (∀ t y, y.1 ∉ Loud (Rr k τ) t → y ∉ Rr k τ t → world k τ t y = blank (fun _ => Kernel.const _ (Measure.dirac false)) t y) ∧
    (∀ t y, y ∈ Rr k τ t → kind k t (y.1.2, y.2) = y.1.1 ∧ τ ≤ (seq (kind k) t y.1.2).count (kind k t (y.1.2, y.2)) + 1) ∧
    (∀ s z, start k s {θ | z = θ} ≤ ((k + 1 : ℕ) : ℝ≥0∞)⁻¹) ∧
    (∀ t x, x ∉ Loud (Rr k τ) (t + 1) → pays k τ t x ≤ 0) ∧ (∀ t x, pays k τ t x ≤ 0 + 1) ∧
    ∀ N, ∑ t ∈ Finset.range N, ∫⁻ x, pays k τ t x ∂life (known (Measure.dirac ()) (start k)) (world k τ) (pol k τ) (t + 1) = ((k + 1 : ℕ) : ℝ≥0∞)⁻¹ * ∑ t ∈ Finset.range N, ((min (k + 1) ((t + 1) / τ) : ℕ) : ℝ≥0∞) := by
  classical
  refine ⟨fun t => (Set.to_countable _).measurableSet, fun t y h1 h2 => ?_, fun t y h => ⟨h.1, h.2⟩, fun s z => ?_, fun t x hx => ?_, fun t x => ?_, fun N => ?_⟩
  · rw [world, Kernel.deterministic_apply, tell, decide_eq_false h2]; simp [blank, Kernel.comap_apply]
  · have : {θ | z = θ} = {z} := by ext; simp [eq_comm]
    rw [start, Kernel.const_apply, even, this, smul_apply, Measure.count_singleton]; simp
  · rw [pays, ite_eq_right]; exact fun h => hx (Or.inr h)
  · unfold pays; split_ifs <;> simp
  · rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [lives hτ, ← count_lt]
    refine congrArg _ (Finset.sum_congr rfl fun θ _ => ?_)
    unfold pays
    refine if_congr ((in_R hτ θ t).trans ?_) rfl rfl
    exact (Nat.le_div_iff_mul_le hτ).symm

lemma blocks (hτ : 0 < τ) (m : ℕ) : 2 * ∑ t ∈ Finset.range (m * τ), (t + 1) / τ + m * τ = m * m * τ + 2 * m := by
  induction m with
  | zero => simp
  | succ m ih =>
    obtain ⟨s, rfl⟩ : ∃ s, τ = s + 1 := ⟨τ - 1, by omega⟩
    have h1 : ∑ t ∈ Finset.range (s + 1), (m * (s + 1) + t + 1) / (s + 1) = m * (s + 1) + 1 := by
      rw [Finset.sum_range_succ, Finset.sum_congr rfl fun t ht => show (m * (s + 1) + t + 1) / (s + 1) = m from by
        have h2 := Finset.mem_range.1 ht
        exact Nat.div_eq_of_lt_le (by omega) (by rw [add_mul]; omega)]
      rw [show m * (s + 1) + s + 1 = (m + 1) * (s + 1) by ring, Nat.mul_div_cancel _ (by omega)]; simp; ring
    rw [show (m + 1) * (s + 1) = m * (s + 1) + (s + 1) by ring, Finset.sum_range_add, h1]
    nlinarith

/-- **`2 φ / m` is the right number, with the constant, up to half of the gain.** `m` trials, `K ≥ m` things, one good: the share got is `φ = ((m - 1) / 2 + 1 / τ) / K`, so `P = 1 / K = 2 φ / (m - 1 + 2 / τ)`, where `needed` asks for `2 φ / (m + 1 / τ)`. With `K = m` about half of the gain, at `P = 1 / m` and not `1.6 / m`. -/
theorem half (hτ : 0 < τ) {m : ℕ} (hm : 0 < m) (hK : m ≤ k + 1) :
    (∑ t ∈ Finset.range (m * τ), ∫⁻ x, pays k τ t x ∂life (known (Measure.dirac ()) (start k)) (world k τ) (pol k τ) (t + 1)).toReal = (((m : ℝ) - 1) / 2 + 1 / τ) / (k + 1 : ℕ) * (m * τ) := by
  rw [met hτ |>.2.2.2.2.2.2 (m * τ), Finset.sum_congr rfl fun t ht => by
    rw [min_eq_right (((Nat.div_le_iff_le_mul_add_pred hτ).2 (by have := Finset.mem_range.1 ht; rw [mul_comm] at this; omega)).trans hK : (t + 1) / τ ≤ k + 1)]]
  have h := blocks hτ m
  have h' : 2 * ((∑ t ∈ Finset.range (m * τ), (t + 1) / τ : ℕ) : ℝ) + m * τ = m * m * τ + 2 * m := by exact_mod_cast h
  have hτ' : (τ : ℝ) ≠ 0 := by exact_mod_cast hτ.ne'
  rw [ENNReal.toReal_mul, ENNReal.toReal_inv, ← Nat.cast_sum, ENNReal.toReal_natCast, ENNReal.toReal_natCast, show ((∑ t ∈ Finset.range (m * τ), (t + 1) / τ : ℕ) : ℝ) = (m * m * τ + 2 * m - m * τ) / 2 by linarith]
  field_simp; ring
end Sweep
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.Sweep.met
#print axioms Bamdp.WholeLife.Sweep.half
