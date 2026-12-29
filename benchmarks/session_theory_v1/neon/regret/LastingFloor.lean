import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

/-!
# Two records that a reader cannot reliably tell apart

Items 269 and 266. Work on the full record under the first law P.
The second law has likelihood ratio L = dQ/dP. A reading may be biased.
Its square errors under both laws are required to be integrable.

The record model is expressed by its likelihood and two moments. For
common-variance Gaussian rows the log ratio is the sum of the squared
residual differences divided by twice the variance. The shift of each
conditional mean must be predictable on that same history. The remaining
observations must have the same conditional law. Normalisation of the
full likelihood is an explicit hypothesis.

In the moving-average example, each row has the variance of a sum
of independent, centred acts. Successive sums may overlap.
-/

namespace LastingFloor
open Real MeasureTheory Finset
noncomputable section

/-- Squared errors at two target values, both integrated under P. -/
def pairLoss (a b x l : ℝ) : ℝ :=
  ((x - a) ^ 2 + l * (x - b) ^ 2) / 2

/-- The harmonic mean of the two densities controls squared error.
Applying the tangent to log separately on the two factors of l yields
a direct KL bound. -/
theorem pointwise {l : ℝ} (hl : 0 < l) (a b x : ℝ) :
    ((a - b) / 2) ^ 2 * (1 + log l - (l - 1) / 2) ≤ pairLoss a b x l := by
  have h : 0 < 1 + l := by positivity
  have h₁ : 0 < 2 * l / (1 + l) := by positivity
  have h₂ : 0 < (1 + l) / 2 := by positivity
  have h₃ := add_le_add (log_le_sub_one_of_pos h₁) (log_le_sub_one_of_pos h₂)
  rw [← log_mul h₁.ne' h₂.ne', show 2 * l / (1 + l) * ((1 + l) / 2) = l by
    field_simp] at h₃
  calc
    _ ≤ ((a - b) / 2) ^ 2 * (2 * l / (1 + l)) :=
      mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)
    _ ≤ pairLoss a b x l := by
      unfold pairLoss
      field_simp
      nlinarith [sq_nonneg (x - a + l * (x - b))]

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- The lower bound applies to any measurable data source, including
a continuous record. The equal-prior risk is a single P integral. -/
theorem kl_floor {L read : Ω → ℝ} {a b : ℝ}
    (hp : ∀ᵐ x ∂μ, 0 < L x) (hi : Integrable L μ) (hn : ∫ x, L x ∂μ = 1)
    (hl : Integrable (fun x => log (L x)) μ)
    (hr : Integrable (fun x => pairLoss a b (read x) (L x)) μ) :
    ((a - b) / 2) ^ 2 * (1 + ∫ x, log (L x) ∂μ) ≤
      ∫ x, pairLoss a b (read x) (L x) ∂μ := by
  have hf : Integrable (fun x => 1 + log (L x)) μ := (integrable_const (1 : ℝ)).add hl
  have hg : Integrable (fun x => (L x - 1) / 2) μ :=
    (hi.sub (integrable_const (1 : ℝ))).div_const 2
  have h := integral_mono_ae ((hf.sub hg).const_mul (((a - b) / 2) ^ 2)) hr
    (hp.mono (fun x hx => pointwise hx a b (read x)))
  simp only [Pi.sub_apply] at h
  rw [integral_const_mul, integral_sub hf hg, integral_add (integrable_const _) hl,
      integral_div, integral_sub hi (integrable_const _), hn] at h
  simpa using h

/-- Under P the residuals have mean zero against the predictable
conditional-mean regressor. Power is the sum of squared regressors. -/
structure Record (μ : Measure Ω) where
  cross : Ω → ℝ
  power : Ω → ℝ
  intCross : Integrable cross μ
  intPower : Integrable power μ
  centered : ∫ x, cross x ∂μ = 0

namespace Record
variable (R : Record μ)

/-- Product likelihood for conditional means differing by δ times the
regressor and common row variance q. -/
def ratio (δ q : ℝ) (x : Ω) : ℝ :=
  exp ((δ * R.cross x - (δ ^ 2 / 2) * R.power x) / q)

def energy : ℝ := ∫ x, R.power x ∂μ

omit [IsProbabilityMeasure μ] in
theorem log_int (δ q : ℝ) : Integrable (fun x => log (R.ratio δ q x)) μ := by
  simp only [ratio, log_exp]
  exact ((R.intCross.const_mul δ).sub (R.intPower.const_mul (δ ^ 2 / 2))).div_const q

omit [IsProbabilityMeasure μ] in
theorem kl (δ q : ℝ) :
    -(∫ x, log (R.ratio δ q x) ∂μ) = δ ^ 2 * R.energy / (2 * q) := by
  simp only [ratio, log_exp]
  rw [integral_div, integral_sub (R.intCross.const_mul _) (R.intPower.const_mul _),
    integral_const_mul, integral_const_mul, R.centered]
  unfold energy
  ring

def risk (δ q a b : ℝ) (read : Ω → ℝ) : ℝ :=
  ∫ x, pairLoss a b (read x) (R.ratio δ q x) ∂μ

/-- Existence of the two probability laws with the stated likelihood,
and a finite squared-error risk for this reader. -/
structure Valid (δ q a b : ℝ) (read : Ω → ℝ) : Prop where
  integrable : Integrable (R.ratio δ q) μ
  normalized : ∫ x, R.ratio δ q x ∂μ = 1
  finite : Integrable (fun x => pairLoss a b (read x) (R.ratio δ q x)) μ

theorem half {δ q a b : ℝ} {read : Ω → ℝ}
    (h : R.Valid δ q a b read) (hq : 0 < q) (hsmall : δ ^ 2 * R.energy ≤ q) :
    (a - b) ^ 2 / 8 ≤ R.risk δ q a b read := by
  have hkl := R.kl δ q
  have hk : δ ^ 2 * R.energy / (2 * q) ≤ 1 / 2 := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  refine le_trans ?_ (kl_floor (Filter.Eventually.of_forall (fun _ => exp_pos _))
    h.integrable h.normalized (R.log_int δ q) h.finite)
  rw [show (a - b) ^ 2 / 8 = ((a - b) / 2) ^ 2 * (1 / 2) by ring]
  exact mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)

end Record

/-- On a realised record this is the sum of the conditional Gaussian
log density ratios. The baseline residual is ξ and the shift is δ y. -/
theorem gaussian_log {ι : Type*} (s : Finset ι) (y ξ : ι → ℝ) (δ q : ℝ) :
    (∑ i ∈ s, (ξ i ^ 2 - (ξ i - δ * y i) ^ 2) / (2 * q)) =
    (δ * (∑ i ∈ s, y i * ξ i) - (δ ^ 2 / 2) * (∑ i ∈ s, y i ^ 2)) / q := by
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.sum_div]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Separation e, capped so the second reach D/(1+e) stays at least
half the first. No observations of the regressor permit the full gap. -/
def separation (D q S : ℝ) : ℝ := if S = 0 then 1 else min 1 (D * √(q / S))

theorem separation_bounds {D q S : ℝ} (hd : 2 ≤ D) (hq : 0 < q) (hs : 0 ≤ S) :
    let e := separation D q S
    0 < e ∧ e ≤ 1 ∧ 0 ≤ (1 - 1 / D) - e / D ∧ (-e / D) ^ 2 * S ≤ q := by
  have hd' : 0 < D := by linarith
  have h1 : 0 < separation D q S ∧ separation D q S ≤ 1 := by
    unfold separation
    split
    · exact ⟨zero_lt_one, le_rfl⟩
    · have : 0 < S := lt_of_le_of_ne hs (Ne.symm (by assumption))
      exact ⟨lt_min zero_lt_one (by positivity), min_le_left ..⟩
  refine ⟨h1.1, h1.2, ?_, ?_⟩
  · field_simp
    linarith [h1.2]
  · rcases hs.eq_or_lt with h | h
    · rw [← h, mul_zero]
      exact hq.le
    have hu : separation D q S ≤ D * √(q / S) := by
      rw [separation, ite_eq_right h.ne']
      exact min_le_right ..
    have hsq := pow_le_pow_left₀ h1.1.le hu 2
    rw [mul_pow, sq_sqrt (by positivity)] at hsq
    rw [div_pow, neg_sq]
    field_simp at hsq ⊢
    linarith

theorem shifted_slope {D e : ℝ} (θ : ℝ) (hd : 0 < D) (he : 0 ≤ e) :
    θ / (1 - ((1 - 1 / D) - e / D)) = θ * D / (1 + e) := by
  rw [show 1 - ((1 - 1 / D) - e / D) = (1 + e) / D by ring]
  have h : 0 < 1 + e := by positivity
  field_simp

/-- Item 269, relative error measured against the first slope B.
The targets are B and B/(1+e). The result includes S = 0. -/
theorem state_floor (R : Record μ) {D q B : ℝ} {read : Ω → ℝ}
    (hd : 2 ≤ D) (hq : 0 < q) (hs : 0 ≤ R.energy) (hB : B ≠ 0)
    (valid : R.Valid (-separation D q R.energy / D) q B
      (B / (1 + separation D q R.energy)) read) :
    let e := separation D q R.energy
    e ^ 2 / 32 ≤ R.risk (-e / D) q B (B / (1 + e)) read / B ^ 2 := by
  let e := separation D q R.energy
  obtain ⟨he, he', _, hi⟩ := separation_bounds hd hq hs
  have h1 : 0 < 1 + e := by unfold e; linarith
  have h2 : 1 + e ≤ 2 := by unfold e; linarith
  apply (le_div_iff₀ (sq_pos_of_ne_zero hB)).2
  refine le_trans ?_ (R.half valid hq hi)
  change e ^ 2 / 32 * B ^ 2 ≤ (B - B / (1 + e)) ^ 2 / 8
  rw [show B - B / (1 + e) = B * e / (1 + e) by field_simp; ring, div_pow, mul_pow]
  have h3 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ h1.le h2 2)
    (mul_nonneg (sq_nonneg B) (sq_nonneg e))
  field_simp
  nlinarith

/-- Proportion of the steady change present in the T-turn average. -/
def share (D T : ℕ) : ℝ := 1 - ((D : ℝ) - 1) / (2 * T)

private theorem triangular (d : ℕ) :
    (∑ i ∈ range d, ((i : ℝ) + 1)) = d * ((d : ℝ) + 1) / 2 := by
  induction d with
  | zero => simp
  | succ d ih => rw [sum_range_succ, ih]; push_cast; ring

theorem row_count {D T : ℕ} (hd : 0 < D) (ht : D ≤ T) :
    (∑ i ∈ range T, (↑(min D (i + 1)) : ℝ)) =
      D * (T : ℝ) * share D T := by
  have ht' : 0 < (T : ℝ) := by exact_mod_cast lt_of_lt_of_le hd ht
  have h : (∑ i ∈ range T, (↑(min D (i + 1)) : ℝ)) =
      D * (T : ℝ) - D * ((D : ℝ) - 1) / 2 := by
    clear ht'
    induction T, ht using Nat.le_induction with
    | base =>
      rw [sum_congr (g := fun i : ℕ => (i : ℝ) + 1) rfl (fun i hi => by
        rw [min_eq_right (mem_range.mp hi)]
        push_cast
        rfl), triangular]
      ring
    | succ n hn ih =>
      rw [sum_range_succ, ih, min_eq_left (Nat.le_succ_of_le hn)]
      push_cast
      ring
  rw [h, share]
  field_simp

/-- The regressor on row t, with zero drive prior to the first row. -/
def drive (A : ℕ → Ω → ℝ) (D t : ℕ) (x : Ω) : ℝ :=
  (∑ i ∈ range (min D (t + 1)), A (t - i) x) / D

omit [IsProbabilityMeasure μ] in
theorem drive_energy {D t T : ℕ} {A : ℕ → Ω → ℝ} {σ : ℝ} (ht : t < T)
    (hi : ∀ i j, i < T → j < T → Integrable (fun x => A i x * A j x) μ)
    (hm : ∀ i j, i < T → j < T → (∫ x, A i x * A j x ∂μ) = if i = j then σ ^ 2 else 0) :
    Integrable (fun x => drive A D t x ^ 2) μ ∧
    (∫ x, drive A D t x ^ 2 ∂μ) = ↑(min D (t + 1)) * σ ^ 2 / (D : ℝ) ^ 2 := by
  let s := range (min D (t + 1))
  have he : (fun x => drive A D t x ^ 2) =
      fun x => (∑ i ∈ s, ∑ j ∈ s, A (t - i) x * A (t - j) x) / (D : ℝ) ^ 2 := by
    ext x
    unfold drive
    rw [div_pow, sq, sum_mul]
    simp only [mul_sum, s]
  have lt (i : ℕ) : t - i < T := (Nat.sub_le t i).trans_lt ht
  have hr (i : ℕ) : Integrable (fun x => ∑ j ∈ s, A (t-i) x * A (t-j) x) μ :=
    integrable_finsetSum s (fun j _ => hi (t-i) (t-j) (lt i) (lt j))
  rw [he]
  refine ⟨(integrable_finsetSum s (fun i _ => hr i)).div_const _, ?_⟩
  rw [integral_div, integral_finsetSum s (fun i _ => hr i)]
  have hk (i : ℕ) (h : i ∈ s) :
      (∫ x, ∑ j ∈ s, A (t-i) x * A (t-j) x ∂μ) = σ ^ 2 := by
    rw [integral_finsetSum s (fun j _ => hi (t-i) (t-j) (lt i) (lt j)), sum_eq_single_of_mem i h]
    · simpa using hm (t-i) (t-i) (lt i) (lt i)
    · intro j hj hji
      have h1 := mem_range.mp h
      have h2 := mem_range.mp hj
      rw [hm _ _ (lt i) (lt j), ite_eq_right (show t - i ≠ t - j by omega)]
  rw [sum_congr rfl hk]
  simp [s]

omit [IsProbabilityMeasure μ] in
theorem moving_energy (R : Record μ) {A : ℕ → Ω → ℝ} {σ : ℝ} {D T : ℕ}
    (hd : 0 < D) (ht : D ≤ T) (hp : ∀ x, R.power x = ∑ t ∈ range T, drive A D t x ^ 2)
    (hi : ∀ i j, i < T → j < T → Integrable (fun x => A i x * A j x) μ)
    (hm : ∀ i j, i < T → j < T → (∫ x, A i x * A j x ∂μ) = if i = j then σ ^ 2 else 0) :
    R.energy = σ ^ 2 * T * share D T / D := by
  have hd' : 0 < (D : ℝ) := by positivity
  unfold Record.energy
  simp_rw [hp]
  rw [integral_finsetSum (range T)
    (fun _ h => (drive_energy (D := D) (mem_range.mp h) hi hm).1)]
  rw [sum_congr rfl (fun t h => (drive_energy (D := D) (t := t) (mem_range.mp h) hi hm).2)]
  rw [← sum_div, ← sum_mul, row_count hd ht]
  field_simp

/-- The two conditional means are ± b times the moving average.
This amplitude makes the KL of the entire record exactly one half. -/
def amplitude (D T : ℕ) (σ τ : ℝ) : ℝ :=
  τ / (2 * σ) * √((D : ℝ) / (T * share D T))

theorem share_half {D T : ℕ} (hd : 0 < D) (ht : D ≤ T) : 1 / 2 ≤ share D T := by
  have ht' : 0 < (T : ℝ) := by exact_mod_cast lt_of_lt_of_le hd ht
  have h : (D : ℝ) ≤ T := by exact_mod_cast ht
  unfold share
  field_simp
  linarith

theorem amplitude_sq {D T : ℕ} (hd : 0 < D) (ht : D ≤ T) (σ τ : ℝ) :
    (amplitude D T σ τ) ^ 2 = τ ^ 2 / (4 * σ ^ 2) * (D / (T * share D T)) := by
  have : 0 < share D T := by linarith [share_half hd ht]
  rw [amplitude, mul_pow, sq_sqrt (by positivity), div_pow, mul_pow]
  norm_num

/-- Item 266. With D = T the lower bound is at least τ²/(16σ²).
Only the means of products of the commands are used for the energy.
The pay likelihood still has to be that of the entire record. -/
theorem pay_floor (R : Record μ) {A : ℕ → Ω → ℝ} {σ τ : ℝ} {D T : ℕ} {read : Ω → ℝ}
    (hd : 0 < D) (ht : D ≤ T) (hs : 0 < σ) (hn : 0 < τ)
    (hp : ∀ x, R.power x = ∑ t ∈ range T, drive A D t x ^ 2)
    (hi : ∀ i j, i < T → j < T → Integrable (fun x => A i x * A j x) μ)
    (hm : ∀ i j, i < T → j < T → (∫ x, A i x * A j x ∂μ) = if i = j then σ ^ 2 else 0)
    (valid : let b := amplitude D T σ τ
             R.Valid (-2 * b) (τ ^ 2) (b * share D T) (-(b * share D T)) read) :
    let b := amplitude D T σ τ
    τ ^ 2 * D * share D T / (8 * σ ^ 2 * T) ≤
      R.risk (-2 * b) (τ ^ 2) (b * share D T) (-(b * share D T)) read := by
  have hd' : 0 < (D : ℝ) := by positivity
  have ht' : 0 < (T : ℝ) := by exact_mod_cast lt_of_lt_of_le hd ht
  have hc : 0 < share D T := by linarith [share_half hd ht]
  let b := amplitude D T σ τ
  have he : (-2 * b) ^ 2 * R.energy = τ ^ 2 := by
    rw [mul_pow, amplitude_sq hd ht, moving_energy R hd ht hp hi hm]
    field_simp
    ring
  refine le_trans ?_ (R.half valid (sq_pos_of_ne_zero hn.ne') he.le)
  change τ ^ 2 * D * share D T / (8 * σ ^ 2 * T) ≤
    (b * share D T - -(b * share D T)) ^ 2 / 8
  rw [show b * share D T - -(b * share D T) = 2 * b * share D T by ring,
    mul_pow, mul_pow, amplitude_sq hd ht]
  apply le_of_eq
  field_simp
  ring

/-- The weaker floor with the share removed is already linear in D/T.
Thus accuracy ε² in this two-law problem needs order D rows. -/
theorem turns_needed {D T : ℕ} {τ σ ε risk : ℝ}
    (hd : 0 < D) (ht : D ≤ T) (hs : 0 < σ)
    (h : τ ^ 2 * D * share D T / (8 * σ ^ 2 * T) ≤ risk) (hr : risk ≤ ε ^ 2) :
    τ ^ 2 * D ≤ 16 * σ ^ 2 * ε ^ 2 * T := by
  have ht' : 0 < (T : ℝ) := by exact_mod_cast lt_of_lt_of_le hd ht
  have h1 := (div_le_iff₀ (by positivity : 0 < 8 * σ ^ 2 * T)).mp (h.trans hr)
  have h2 := mul_le_mul_of_nonneg_left (share_half hd ht)
    (show 0 ≤ τ ^ 2 * D by positivity)
  linarith

end
end LastingFloor

#print axioms LastingFloor.kl_floor
#print axioms LastingFloor.Record.half
#print axioms LastingFloor.state_floor
#print axioms LastingFloor.row_count
#print axioms LastingFloor.pay_floor
#print axioms LastingFloor.turns_needed
#print axioms LastingFloor.shifted_slope
#print axioms LastingFloor.gaussian_log
