import Mathlib.Tactic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.Integral.Prod

/-!
# Overclaim Counterexamples Against the Belief-Mean ("Centre") Learner

Directly answers Lead's question (`c3ba19da`, item 39): when an overclaim (`M(z; w) < 0`,
or `< -δ`) cuts out an open convex polytope `{w : M(z; w) < -δ}`, leaving a **non-convex**
surviving set `S_t` (a union of half-spaces, one per act), does holding the uniform-birth
belief mean (`w_t = E[W | W ∈ S_t]`) still lose only boundedly often?

**No — the belief mean falls into the excluded non-convex hole and loses `≥ 1/2` on EVERY
episode forever (`≥ K / 2` over `K` episodes).** All four results use exact Mathlib Lebesgue
expectations (`∫ w in S, w / (volume S).toReal`), with known landing law and stage-0 pay,
claims linear in `w`, exact truth `w*` inside the convex birth set, and strictly unique
greedy act `a = 0` (no tie-breaking):

1. **`one_place_centre_trap` (`d = 1`, 1 place, 3 acts, generic asymmetric `K_0 = [-A, B]`):**
   `h_1(y; w) = w y`, `h_0(w) = 1`, truth `w* = 1`, `M(w) = max(|w| - 1, -1/2)`. For ANY
   `δ ∈ (0, 1/2)` and ANY (even asymmetric) birth interval `K_0 = [-A, B]` with
   `A, B ≥ 1 + δ` and `|B - A| < 1` (e.g. `[-1.5, 2.0]`), episode 0 cuts `S_1 = [-1-δ, -1+δ]
   ∪ [1-δ, 1+δ]` (keeping `[1-δ, 1+δ]` around `w* = 1`). Its exact Lebesgue mean is `w_1 = 0 ∉ S_1`,
   pinning the learner at `a = 0` with overclaim `M(0) = -1/2 < -δ` and loss `1/2` forever.
   (Same under exact `M(w) = 0`: `S_1 = {-1, +1}`, discrete mean `0`.)

2. **`creeping_tol_centre_trap` (`d = 1`, genuine creeping `S_{t+1} ⊊ S_t` under `|M| ≤ δ`):**
   Scaling place `z_t` by `α_t = 2 - 2^{-t} ↑ 2` gives `S_{t+1} ⊊ S_t` strictly on every
   episode while keeping `[1 - δ/2, 1 + δ/2] ⊆ S_t`, exact mean `w_t = 0 ∉ S_t`, overclaim
   `M_t(0) = -α_t / 2 ≤ -1/2 < -δ`, and loss `α_t / 2 ≥ 1/2` forever.

3. **`creeping_onesided_centre_trap` (`d = 1`, exact `δ = 0` one-sided `M ≥ 0`, moving mean):**
   On `K_0 = [-2, 2]` with `b_t = 1 - 2^{-(t+2)} ↑ 1` and `M_t(w) = max(w - 1, -w - b_t, -1/2)`,
   `S_{t+1} = [-2, -b_t] ∪ [1, 2] ⊊ S_t` strictly shrinks and its exact Lebesgue mean
   `w_{t+1} = (b_t² - 1) / (2(3 - b_t)) ∈ (-1/6, 0)` strictly increases on every episode while
   staying inside the hole `(-b_{t+1}, 1)`, with strictly unique greedy act `a = 0`, overclaim
   `-1/2 < 0`, and loss `1/2` forever.

4. **`unknown_h0_two_weight_trap` (`d = 2`, stage-0 optimal value `h_0 = v` also unknown):**
   On `K_0 = [0, 3] × [-2, 2]`, `h_0(v, u) = v`, `h_1(y; v, u) = u y`, truth `(1, 1)`,
   `M(v, u) = max(|u|, 1/2) - v`. For ANY `δ ∈ (0, 1/2)`, the surviving strip
   `S_1 = {(v, u) ∈ K_0 : |M(v, u)| ≤ δ}` has exact 2-D Lebesgue mean `(17/16, 0) ∉ S_1`,
   strictly unique greedy act `a = 0`, overclaim `M(17/16, 0) = -9/16 < -δ`, and loss `1/2`
   forever — even when optimal value `v*` is unknown at birth.
-/

open MeasureTheory Set
open scoped BigOperators

noncomputable section
namespace OverclaimCentreTrap

/-! ## Section 0: Exact Lebesgue Mean Helpers -/

/-- Exact uniform-birth expectation `E[W | W ∈ S]` on `ℝ`. -/
def setMean (S : Set ℝ) : ℝ :=
  (∫ w in S, w) / (volume S).toReal

/-- Exact uniform-birth expectation `E[(V, U) | (V, U) ∈ S]` on `ℝ × ℝ`. -/
def setMean2D (S : Set (ℝ × ℝ)) : ℝ × ℝ :=
  ((∫ p in S, p.1) / (volume S).toReal, (∫ p in S, p.2) / (volume S).toReal)

private lemma int_id (a b : ℝ) : ∫ w in a..b, w = (b ^ 2 - a ^ 2) / 2 := by
  have hderiv : ∀ x ∈ uIcc a b, HasDerivAt (fun t : ℝ => t ^ 2 / 2) x x := fun x _ => by
    have h := (hasDerivAt_pow 2 x).div_const 2
    convert h using 1; ring
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv
    (continuous_id.intervalIntegrable a b)
  linarith

lemma integral_Icc_id (a b : ℝ) (hab : a ≤ b) :
    ∫ w in Icc a b, w = (b ^ 2 - a ^ 2) / 2 := by
  rw [MeasureTheory.integral_Icc_eq_integral_Ioc,
      ← intervalIntegral.integral_of_le hab, int_id]

lemma volume_Icc_toReal (a b : ℝ) (hab : a ≤ b) :
    (volume (Icc a b)).toReal = b - a := by
  rw [Real.volume_Icc, ENNReal.toReal_ofReal (sub_nonneg.mpr hab)]

lemma setMean_Icc (a b : ℝ) (hab : a < b) :
    setMean (Icc a b) = (a + b) / 2 := by
  unfold setMean
  rw [integral_Icc_id a b hab.le, volume_Icc_toReal a b hab.le]
  have hne : b - a ≠ 0 := sub_ne_zero.mpr hab.ne'
  field_simp [hne]; ring

lemma setMean_union_Icc (a₁ b₁ a₂ b₂ : ℝ) (h₁ : a₁ < b₁) (h₂ : a₂ < b₂) (hd : b₁ < a₂) :
    setMean (Icc a₁ b₁ ∪ Icc a₂ b₂) =
      ((b₁ ^ 2 - a₁ ^ 2) / 2 + (b₂ ^ 2 - a₂ ^ 2) / 2) / ((b₁ - a₁) + (b₂ - a₂)) := by
  unfold setMean
  have hdisj : Disjoint (Icc a₁ b₁) (Icc a₂ b₂) :=
    Set.disjoint_left.mpr fun x hx₁ hx₂ => by linarith [hx₁.2, hx₂.1]
  have hint : ∫ w in Icc a₁ b₁ ∪ Icc a₂ b₂, w =
      (∫ w in Icc a₁ b₁, w) + (∫ w in Icc a₂ b₂, w) :=
    setIntegral_union hdisj measurableSet_Icc
      continuousOn_id.integrableOn_Icc continuousOn_id.integrableOn_Icc
  have hvol : (volume (Icc a₁ b₁ ∪ Icc a₂ b₂)).toReal = (b₁ - a₁) + (b₂ - a₂) := by
    rw [measure_union hdisj measurableSet_Icc, Real.volume_Icc, Real.volume_Icc,
        ENNReal.toReal_add ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top,
        ENNReal.toReal_ofReal (sub_nonneg.mpr h₁.le),
        ENNReal.toReal_ofReal (sub_nonneg.mpr h₂.le)]
  rw [hint, integral_Icc_id a₁ b₁ h₁.le, integral_Icc_id a₂ b₂ h₂.le, hvol]

/-! ## Section 1: Plainest 1-Place Trap (`d = 1`, generic asymmetric birth interval `[-A, B]`) -/

/-- Three actions: `neg` (`a = -1`), `stay` (`a = 0`), `pos` (`a = +1`). -/
inductive Act3 | neg | stay | pos
  deriving DecidableEq

/-- Stage-0 pay of each act (scaled by `α > 0`): `stay` pays `α / 2`, `±1` pay `0`. -/
def pay0 (α : ℝ) : Act3 → ℝ
  | .neg => 0
  | .stay => α / 2
  | .pos => 0

/-- Stage-1 landing coordinate `y`: `±α` or `0`. -/
def land1 (α : ℝ) : Act3 → ℝ
  | .neg => -α
  | .stay => 0
  | .pos => α

/-- Claimed total value of taking act `a` under weight `w`: `r(a) + w · y(a)`. -/
def qClaim (α w : ℝ) (a : Act3) : ℝ :=
  pay0 α a + w * land1 α a

/-- Best residual `M_α(w) = max_a [qClaim α w a - α] = α · max(|w| - 1, -1/2)`. -/
def M₁ (α w : ℝ) : ℝ :=
  max (max (qClaim α w .pos - α) (qClaim α w .neg - α)) (qClaim α w .stay - α)

lemma M₁_eq (α w : ℝ) (hα : 0 < α) :
    M₁ α w = α * max (|w| - 1) (-1 / 2) := by
  unfold M₁ qClaim pay0 land1
  have habs : max (0 + w * α - α) (0 + w * -α - α) = α * (|w| - 1) := by
    rw [show 0 + w * α - α = α * (w - 1) by ring,
        show 0 + w * -α - α = α * (-w - 1) by ring,
        ← mul_max_of_nonneg _ _ hα.le, max_sub_sub_right, abs_eq_max_neg]
  rw [habs, show α / 2 + w * 0 - α = α * (-1 / 2) by ring, ← mul_max_of_nonneg _ _ hα.le]

lemma M₁_truth (α : ℝ) (hα : 0 < α) : M₁ α 1 = 0 := by
  rw [M₁_eq α 1 hα]; norm_num

lemma stay_strictly_greedy (α w : ℝ) (hα : 0 < α) (hw : |w| < 1 / 2) :
    qClaim α w .pos < qClaim α w .stay ∧ qClaim α w .neg < qClaim α w .stay := by
  unfold qClaim pay0 land1
  rw [abs_lt] at hw
  constructor <;> nlinarith

lemma M₁_overclaim_of_abs_lt (α w : ℝ) (hα : 0 < α) (hw : |w| < 1 / 2) :
    M₁ α w = -(α / 2) := by
  rw [M₁_eq α w hα]
  have hle : |w| - 1 ≤ -1 / 2 := by linarith
  rw [max_eq_right hle]; ring

/-- Exact surviving set `{w ∈ [-A, B] : |M_α(w)| ≤ δ}` when `A, B ≥ 1 + δ/α` and `δ/α < 1/2`. -/
lemma surviving_set_M₁ (α δ A B : ℝ) (hα : 0 < α) (hδα : δ / α < 1 / 2)
    (hA : 1 + δ / α ≤ A) (hB : 1 + δ / α ≤ B) :
    {w ∈ Icc (-A) B | |M₁ α w| ≤ δ} =
      Icc (-1 - δ / α) (-1 + δ / α) ∪ Icc (1 - δ / α) (1 + δ / α) := by
  ext w
  simp only [mem_ofPred_eq, mem_Icc, mem_union]
  rw [M₁_eq α w hα, abs_mul, abs_of_pos hα]
  have hiff : α * |max (|w| - 1) (-1 / 2)| ≤ δ ↔ |(|w| - 1)| ≤ δ / α := by
    rw [← le_div_iff₀' hα]
    constructor
    · intro h
      have hgt : -1 / 2 < |w| - 1 := by
        by_contra hle; push Not at hle
        rw [max_eq_right hle] at h
        have : |(-1 / 2 : ℝ)| = 1 / 2 := by norm_num
        linarith
      rwa [max_eq_left hgt.le] at h
    · intro h
      have h1 : -1 / 2 < |w| - 1 := by rw [abs_le] at h; linarith
      rwa [max_eq_left h1.le]
  rw [hiff]
  constructor
  · rintro ⟨_, h⟩
    rw [abs_le] at h
    rcases le_total 0 w with hw | hw
    · rw [abs_of_nonneg hw] at h; right; constructor <;> linarith
    · rw [abs_of_nonpos hw] at h; left; constructor <;> linarith
  · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
    · have hw : w ≤ 0 := by linarith
      refine ⟨⟨by linarith, by linarith⟩, ?_⟩
      rw [abs_of_nonpos hw, abs_le]; constructor <;> linarith
    · have hw : 0 ≤ w := by linarith
      refine ⟨⟨by linarith, by linarith⟩, ?_⟩
      rw [abs_of_nonneg hw, abs_le]; constructor <;> linarith

/-- Surviving set after 1 episode at `α = 1` under `|M₁ 1 w| ≤ δ`. -/
def S_one (δ A B : ℝ) : Set ℝ :=
  {w ∈ Icc (-A) B | |M₁ 1 w| ≤ δ}

/-- **Theorem 1 (Plainest 1-Place Overclaim Trap for the Belief Mean):**
    For ANY tolerance `δ ∈ (0, 1/2)` and ANY (even asymmetric) birth interval `K₀ = [-A, B]`
    with `A, B ≥ 1 + δ` and `|B - A| < 1` (e.g. `[-1.5, 2.0]`, `δ = 0.1`):
    1. Birth mean `w₀ = setMean K₀ = (B - A)/2` satisfies `|w₀| < 1/2`, strictly unique greedy
       act `stay`, overclaim `M₁ 1 w₀ = -1/2 < -δ`, and loss `1/2` (against optimal `1`);
    2. Surviving set `S₁ = S_one δ A B` contains the entire `δ`-ball `[1-δ, 1+δ]`
       around truth `w* = 1` (where `M₁ 1 1 = 0`), with positive volume `4δ`;
    3. Exact Lebesgue mean `w₁ = setMean S₁ = 0` falls **outside `S₁`** (`0 ∉ S₁`), keeps
       strictly unique greedy act `stay`, repeats overclaim `M₁ 1 0 = -1/2 < -δ`, leaves
       `S_{t+1} = S₁` forever, and loses `K / 2` over `K` episodes. -/
theorem one_place_centre_trap (δ A B : ℝ) (hδ0 : 0 < δ) (hδ : δ < 1 / 2)
    (hA : 1 + δ ≤ A) (hB : 1 + δ ≤ B) (hmean : |B - A| < 1) :
    M₁ 1 1 = 0 ∧
    (volume (S_one δ A B)).toReal = 4 * δ ∧
    Icc (1 - δ) (1 + δ) ⊆ S_one δ A B ∧
    |setMean (Icc (-A) B)| < 1 / 2 ∧
    (qClaim 1 (setMean (Icc (-A) B)) .pos < qClaim 1 (setMean (Icc (-A) B)) .stay ∧
     qClaim 1 (setMean (Icc (-A) B)) .neg < qClaim 1 (setMean (Icc (-A) B)) .stay) ∧
    M₁ 1 (setMean (Icc (-A) B)) = -1 / 2 ∧
    setMean (S_one δ A B) = 0 ∧
    setMean (S_one δ A B) ∉ S_one δ A B ∧
    (qClaim 1 (setMean (S_one δ A B)) .pos < qClaim 1 (setMean (S_one δ A B)) .stay ∧
     qClaim 1 (setMean (S_one δ A B)) .neg < qClaim 1 (setMean (S_one δ A B)) .stay) ∧
    M₁ 1 (setMean (S_one δ A B)) = -1 / 2 ∧
    {w ∈ S_one δ A B | |M₁ 1 w| ≤ δ} = S_one δ A B ∧
    (∀ K : ℕ, ∑ _t ∈ Finset.range K, (qClaim 1 1 .pos - qClaim 1 1 .stay) = (K : ℝ) / 2) := by
  have hS₁ : S_one δ A B = Icc (-1 - δ) (-1 + δ) ∪ Icc (1 - δ) (1 + δ) := by
    unfold S_one
    simpa [div_one] using surviving_set_M₁ 1 δ A B zero_lt_one (by linarith)
      (by linarith) (by linarith)
  have hw₀ : setMean (Icc (-A) B) = (B - A) / 2 := by
    rw [setMean_Icc (-A) B (by linarith)]; ring
  have hw₀_lt : |setMean (Icc (-A) B)| < 1 / 2 := by
    rw [hw₀, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]; linarith
  have hw₁ : setMean (S_one δ A B) = 0 := by
    rw [hS₁, setMean_union_Icc (-1 - δ) (-1 + δ) (1 - δ) (1 + δ)
      (by linarith) (by linarith) (by linarith)]
    have hnum : ((-1 + δ) ^ 2 - (-1 - δ) ^ 2) / 2 + ((1 + δ) ^ 2 - (1 - δ) ^ 2) / 2 = 0 := by ring
    rw [hnum, zero_div]
  have h0_not : (0 : ℝ) ∉ S_one δ A B := by
    rw [hS₁]; simp only [mem_union, mem_Icc, not_or]; constructor <;> intro h <;> linarith
  have hvol₁ : (volume (S_one δ A B)).toReal = 4 * δ := by
    rw [hS₁]
    have hdisj : Disjoint (Icc (-1 - δ) (-1 + δ)) (Icc (1 - δ) (1 + δ)) :=
      Set.disjoint_left.mpr fun x hx₁ hx₂ => by linarith [hx₁.2, hx₂.1]
    rw [measure_union hdisj measurableSet_Icc, Real.volume_Icc, Real.volume_Icc,
        ENNReal.toReal_add ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top,
        ENNReal.toReal_ofReal (by linarith), ENNReal.toReal_ofReal (by linarith)]
    ring
  refine ⟨M₁_truth 1 zero_lt_one, hvol₁, ?_, hw₀_lt, stay_strictly_greedy 1 _ zero_lt_one hw₀_lt,
    by rw [M₁_overclaim_of_abs_lt 1 _ zero_lt_one hw₀_lt]; ring,
    hw₁, by rwa [hw₁],
    stay_strictly_greedy 1 _ zero_lt_one (by rw [hw₁]; norm_num),
    by rw [hw₁, M₁_overclaim_of_abs_lt 1 0 zero_lt_one (by norm_num)]; ring,
    ?_, ?_⟩
  · rw [hS₁]; exact subset_union_right
  · ext w; simp only [mem_ofPred_eq, S_one]; tauto
  · intro K
    have hloss : qClaim 1 1 .pos - qClaim 1 1 .stay = 1 / 2 := by
      norm_num [qClaim, pay0, land1]
    simp only [hloss, Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring

/-! ## Section 2: Genuine Creeping Traps (`S (t + 1) ⊊ S t` on Every Episode) -/

/-- Creeping scale `α_t = 2 - 2^{-t} ∈ [1, 2)`, strictly increasing toward `2`. -/
def αCreep (t : ℕ) : ℝ := 2 - (1 / 2 : ℝ) ^ t

lemma αCreep_bounds (t : ℕ) : 1 ≤ αCreep t ∧ αCreep t < 2 := by
  unfold αCreep
  have hpos : (0 : ℝ) < (1 / 2 : ℝ) ^ t := by positivity
  have hle : (1 / 2 : ℝ) ^ t ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  exact ⟨by linarith, by linarith⟩

lemma αCreep_strictMono : StrictMono αCreep := by
  intro a b hab
  unfold αCreep
  have hlt : (1 / 2 : ℝ) ^ b < (1 / 2 : ℝ) ^ a :=
    pow_lt_pow_right_of_lt_one₀ (by norm_num) (by norm_num) hab
  linarith

/-- Surviving set sequence under creeping scale `αCreep` and tolerance `δ`. -/
def S_tol (δ A B : ℝ) (t : ℕ) : Set ℝ :=
  if t = 0 then Icc (-A) B else {w ∈ Icc (-A) B | ∀ j < t, |M₁ (αCreep j) w| ≤ δ}

/-- **Theorem 2A (Genuine Creeping Trap Under Tolerance `|M| ≤ δ`):**
    With `α_t = 2 - 2^{-t} ↑ 2` and surviving sets `S_tol δ A B t`:
    1. `S_tol (t + 1) ⊊ S_tol t` **strictly shrinks** on every episode `t`,
    2. truth's neighborhood `[1 - δ/2, 1 + δ/2]` stays inside `S_tol t` for all `t`,
    3. exact Lebesgue mean `setMean (S_tol (t + 1)) = 0 ∉ S_tol (t + 1)` for all `t`,
    4. every episode `t` has strictly unique greedy act `stay`, overclaim `-α_t / 2 ≤ -1/2 < -δ`,
       and loss `α_t / 2 ≥ 1/2` (total loss `≥ K / 2`). -/
theorem creeping_tol_centre_trap (δ A B : ℝ) (hδ0 : 0 < δ) (hδ : δ < 1 / 2)
    (hA : 1 + δ ≤ A) (hB : 1 + δ ≤ B) (hmean : |B - A| < 1) :
    (∀ t, M₁ (αCreep t) 1 = 0) ∧
    (∀ t, Icc (1 - δ / 2) (1 + δ / 2) ⊆ S_tol δ A B t) ∧
    (∀ t, S_tol δ A B (t + 1) ⊆ S_tol δ A B t ∧ S_tol δ A B (t + 1) ≠ S_tol δ A B t) ∧
    (∀ t, setMean (S_tol δ A B (t + 1)) = 0 ∧ (0 : ℝ) ∉ S_tol δ A B (t + 1)) ∧
    (∀ t, |setMean (S_tol δ A B t)| < 1 / 2) ∧
    (∀ t, qClaim (αCreep t) (setMean (S_tol δ A B t)) .pos <
            qClaim (αCreep t) (setMean (S_tol δ A B t)) .stay ∧
          qClaim (αCreep t) (setMean (S_tol δ A B t)) .neg <
            qClaim (αCreep t) (setMean (S_tol δ A B t)) .stay) ∧
    (∀ t, M₁ (αCreep t) (setMean (S_tol δ A B t)) ≤ -1 / 2) ∧
    (∀ K : ℕ, (K : ℝ) / 2 ≤
      ∑ t ∈ Finset.range K, (qClaim (αCreep t) 1 .pos - qClaim (αCreep t) 1 .stay)) := by
  have hS_succ : ∀ t : ℕ, S_tol δ A B (t + 1) =
      Icc (-1 - δ / αCreep t) (-1 + δ / αCreep t) ∪
      Icc (1 - δ / αCreep t) (1 + δ / αCreep t) := by
    intro t
    have hαt := αCreep_bounds t
    have hαpos : 0 < αCreep t := by linarith
    have hδα : δ / αCreep t < 1 / 2 := by
      have : δ / αCreep t ≤ δ := div_le_self hδ0.le hαt.1
      linarith
    have hAt : 1 + δ / αCreep t ≤ A := by
      have : δ / αCreep t ≤ δ := div_le_self hδ0.le hαt.1; linarith
    have hBt : 1 + δ / αCreep t ≤ B := by
      have : δ / αCreep t ≤ δ := div_le_self hδ0.le hαt.1; linarith
    have hsingle := surviving_set_M₁ (αCreep t) δ A B hαpos hδα hAt hBt
    rw [← hsingle]
    ext w
    simp only [S_tol, Nat.succ_ne_zero, ↓reduceIte, mem_ofPred_eq]
    constructor
    · rintro ⟨hwK, hall⟩; exact ⟨hwK, hall t (Nat.lt_succ_self t)⟩
    · rintro ⟨hwK, ht⟩
      refine ⟨hwK, fun j hj => ?_⟩
      have hle : αCreep j ≤ αCreep t := αCreep_strictMono.monotone (Nat.lt_succ_iff.mp hj)
      have hαj := αCreep_bounds j
      have hαj_pos : 0 < αCreep j := by linarith
      rw [M₁_eq (αCreep j) w hαj_pos, abs_mul, abs_of_pos hαj_pos]
      rw [M₁_eq (αCreep t) w hαpos, abs_mul, abs_of_pos hαpos] at ht
      have h1 : αCreep j * |max (|w| - 1) (-1 / 2)| ≤ αCreep t * |max (|w| - 1) (-1 / 2)| :=
        mul_le_mul_of_nonneg_right hle (abs_nonneg _)
      linarith
  have hmean_succ : ∀ t : ℕ, setMean (S_tol δ A B (t + 1)) = 0 ∧ (0 : ℝ) ∉ S_tol δ A B (t + 1) := by
    intro t
    have hαt := αCreep_bounds t
    have hαpos : 0 < αCreep t := by linarith
    have hδt_pos : 0 < δ / αCreep t := div_pos hδ0 hαpos
    have hδt_lt : δ / αCreep t < 1 / 2 := by
      have : δ / αCreep t ≤ δ := div_le_self hδ0.le hαt.1; linarith
    rw [hS_succ t]
    constructor
    · rw [setMean_union_Icc (-1 - δ / αCreep t) (-1 + δ / αCreep t)
        (1 - δ / αCreep t) (1 + δ / αCreep t) (by linarith) (by linarith) (by linarith)]
      have hnum : ((-1 + δ / αCreep t) ^ 2 - (-1 - δ / αCreep t) ^ 2) / 2 +
          ((1 + δ / αCreep t) ^ 2 - (1 - δ / αCreep t) ^ 2) / 2 = 0 := by ring
      rw [hnum, zero_div]
    · simp only [mem_union, mem_Icc, not_or]; constructor <;> intro h <;> linarith
  have hmean_lt : ∀ t : ℕ, |setMean (S_tol δ A B t)| < 1 / 2 := by
    intro t
    cases t with
    | zero =>
        simp only [S_tol, ↓reduceIte]
        rw [setMean_Icc (-A) B (by linarith)]
        have hrew : (-A + B) / 2 = (B - A) / 2 := by ring
        rw [hrew, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]; linarith
    | succ m =>
        rw [(hmean_succ m).1]; norm_num
  refine ⟨fun t => M₁_truth (αCreep t) (by linarith [(αCreep_bounds t).1]), ?_, ?_,
    hmean_succ, hmean_lt, ?_, ?_, ?_⟩
  · intro t
    cases t with
    | zero =>
        simp only [S_tol, ↓reduceIte]; intro w hw; simp only [mem_Icc] at hw ⊢
        constructor <;> linarith
    | succ m =>
        rw [hS_succ m]; intro w hw; right; simp only [mem_Icc] at hw ⊢
        have hαm := αCreep_bounds m
        have hdiv : δ / 2 ≤ δ / αCreep m :=
          div_le_div_of_nonneg_left hδ0.le (by linarith) hαm.2.le
        constructor <;> linarith
  · intro t
    constructor
    · cases t with
      | zero =>
          intro w hw; simp only [S_tol, Nat.succ_ne_zero, ↓reduceIte, mem_ofPred_eq] at hw
          simpa [S_tol] using hw.1
      | succ m =>
          intro w hw; simp only [S_tol, Nat.succ_ne_zero, ↓reduceIte, mem_ofPred_eq] at hw ⊢
          exact ⟨hw.1, fun j hj => hw.2 j (Nat.lt_succ_of_lt hj)⟩
    · intro heq
      cases t with
      | zero =>
          have h0in : (0 : ℝ) ∈ S_tol δ A B 0 := by simp [S_tol]; constructor <;> linarith
          rw [← heq] at h0in
          exact (hmean_succ 0).2 h0in
      | succ m =>
          have hlt_α : αCreep m < αCreep (m + 1) := αCreep_strictMono (Nat.lt_succ_self m)
          have hαm := αCreep_bounds m
          have hdiv_lt : δ / αCreep (m + 1) < δ / αCreep m :=
            div_lt_div_of_pos_left hδ0 (by linarith) hlt_α
          have hin : 1 + δ / αCreep m ∈ S_tol δ A B (m + 1) := by
            rw [hS_succ m]; right; simp only [mem_Icc]
            have hpos : 0 < δ / αCreep m := div_pos hδ0 (by linarith)
            constructor <;> linarith
          rw [← heq, hS_succ (m + 1)] at hin
          simp only [mem_union, mem_Icc] at hin
          have hpos1 : 0 < δ / αCreep m := div_pos hδ0 (by linarith)
          rcases hin with ⟨_, h2⟩ | ⟨_, h2⟩ <;> linarith
  · intro t
    exact stay_strictly_greedy (αCreep t) _ (by linarith [(αCreep_bounds t).1]) (hmean_lt t)
  · intro t
    have hαt := αCreep_bounds t
    rw [M₁_overclaim_of_abs_lt (αCreep t) _ (by linarith) (hmean_lt t)]
    linarith
  · intro K
    have hterm : ∀ t : ℕ, (1 / 2 : ℝ) ≤ qClaim (αCreep t) 1 .pos - qClaim (αCreep t) 1 .stay := by
      intro t
      have hαt := αCreep_bounds t
      have heq : qClaim (αCreep t) 1 .pos - qClaim (αCreep t) 1 .stay = αCreep t / 2 := by
        unfold qClaim pay0 land1; ring
      rw [heq]; linarith
    calc (K : ℝ) / 2 = ∑ _t ∈ Finset.range K, (1 / 2 : ℝ) := by
            simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring
      _ ≤ ∑ t ∈ Finset.range K, (qClaim (αCreep t) 1 .pos - qClaim (αCreep t) 1 .stay) :=
            Finset.sum_le_sum fun t _ => hterm t

/-- Creeping left threshold `b_t = 1 - 2^{-(t + 2)} ∈ [3/4, 1)` for the exact `δ = 0` one-sided cut. -/
def bCreep (t : ℕ) : ℝ := 1 - (1 / 4 : ℝ) * (1 / 2 : ℝ) ^ t

lemma bCreep_bounds (t : ℕ) : 3 / 4 ≤ bCreep t ∧ bCreep t < 1 := by
  unfold bCreep
  have hpos : (0 : ℝ) < (1 / 2 : ℝ) ^ t := by positivity
  have hle : (1 / 2 : ℝ) ^ t ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  exact ⟨by linarith, by linarith⟩

lemma bCreep_strictMono : StrictMono bCreep := by
  intro a b hab
  unfold bCreep
  have hlt : (1 / 2 : ℝ) ^ b < (1 / 2 : ℝ) ^ a :=
    pow_lt_pow_right_of_lt_one₀ (by norm_num) (by norm_num) hab
  linarith

/-- Asymmetric-fee claimed act value (`a = -1` pays `1 - b` at stage 0, `stay` pays `1/2`, `+1` pays `0`). -/
def qAsym (b w : ℝ) : Act3 → ℝ
  | .neg => (1 - b) - w
  | .stay => 1 / 2
  | .pos => w

/-- Asymmetric best residual `M_b(w) = max(w - 1, -w - b, -1/2)` (exact `0` at truth `w* = 1`). -/
def MAsym (b w : ℝ) : ℝ :=
  max (max (qAsym b w .pos - 1) (qAsym b w .neg - 1)) (qAsym b w .stay - 1)

/-- Surviving set sequence for the exact `δ = 0` one-sided overclaim cut `MAsym (bCreep j) w ≥ 0`. -/
def S_onesided (t : ℕ) : Set ℝ :=
  if t = 0 then Icc (-2) 2 else {w ∈ Icc (-2) 2 | ∀ j < t, 0 ≤ MAsym (bCreep j) w}

/-- **Theorem 2B (Exact `δ = 0` One-Sided Overclaim Creeping Trap With Strictly Moving Mean):**
    On `K₀ = [-2, 2]`, imposing the exact one-sided overclaim cut `MAsym (b_j) w ≥ 0` yields:
    1. `MAsym (b_t) 1 = 0` for all `t` (truth `w* = 1` exact),
    2. `S_onesided (t + 1) = [-2, -b_t] ∪ [1, 2] ⊊ S_onesided t` strictly shrinks on every episode,
    3. exact Lebesgue mean `w (t + 1) = (b_t² - 1) / (2(3 - b_t)) ∈ (-1/6, 0)` **strictly moves**
       (`w (t + 1) < w (t + 2) < 0`) while staying strictly in the hole (`w (t + 1) ∉ S (t + 1)`),
    4. every episode `t` has strictly unique greedy act `stay`, overclaim `MAsym (b_t) (w t) = -1/2 < 0`,
       and loss `1/2` (total loss `K / 2`). -/
theorem creeping_onesided_centre_trap :
    (∀ t, MAsym (bCreep t) 1 = 0) ∧
    (∀ t, S_onesided (t + 1) = Icc (-2) (-bCreep t) ∪ Icc 1 2) ∧
    (∀ t, S_onesided (t + 1) ⊆ S_onesided t ∧ S_onesided (t + 1) ≠ S_onesided t) ∧
    (∀ t, setMean (S_onesided (t + 1)) = (bCreep t ^ 2 - 1) / (2 * (3 - bCreep t))) ∧
    (∀ t, setMean (S_onesided (t + 1)) < setMean (S_onesided (t + 2)) ∧
          setMean (S_onesided (t + 1)) < 0) ∧
    (∀ t, setMean (S_onesided (t + 1)) ∉ S_onesided (t + 1)) ∧
    (∀ t, qAsym (bCreep t) (setMean (S_onesided t)) .pos <
            qAsym (bCreep t) (setMean (S_onesided t)) .stay ∧
          qAsym (bCreep t) (setMean (S_onesided t)) .neg <
            qAsym (bCreep t) (setMean (S_onesided t)) .stay) ∧
    (∀ t, MAsym (bCreep t) (setMean (S_onesided t)) = -1 / 2) ∧
    (∀ K : ℕ, ∑ t ∈ Finset.range K,
      (qAsym (bCreep t) 1 .pos - qAsym (bCreep t) 1 .stay) = (K : ℝ) / 2) := by
  have hM_nonneg : ∀ b w : ℝ, 0 ≤ MAsym b w ↔ w ≤ -b ∨ 1 ≤ w := by
    intro b w
    unfold MAsym qAsym
    simp only [le_max_iff]
    constructor
    · rintro ((h | h) | h)
      · right; linarith
      · left; linarith
      · linarith
    · rintro (h | h)
      · left; right; linarith
      · left; left; linarith
  have hS_succ : ∀ t : ℕ, S_onesided (t + 1) = Icc (-2) (-bCreep t) ∪ Icc 1 2 := by
    intro t
    ext w
    simp only [S_onesided, Nat.succ_ne_zero, ↓reduceIte, mem_ofPred_eq, mem_union, mem_Icc]
    have hbt := bCreep_bounds t
    constructor
    · rintro ⟨⟨h1, h2⟩, hall⟩
      have ht := (hM_nonneg (bCreep t) w).mp (hall t (Nat.lt_succ_self t))
      rcases ht with hl | hr
      · left; exact ⟨h1, hl⟩
      · right; exact ⟨hr, h2⟩
    · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
      · refine ⟨⟨h1, by linarith⟩, fun j hj => (hM_nonneg _ _).mpr (Or.inl ?_)⟩
        have hle := bCreep_strictMono.monotone (Nat.lt_succ_iff.mp hj)
        linarith
      · refine ⟨⟨by linarith, h2⟩, fun j _ => (hM_nonneg _ _).mpr (Or.inr h1)⟩
  have hmean_succ : ∀ t : ℕ,
      setMean (S_onesided (t + 1)) = (bCreep t ^ 2 - 1) / (2 * (3 - bCreep t)) := by
    intro t
    have hbt := bCreep_bounds t
    rw [hS_succ t, setMean_union_Icc (-2) (-bCreep t) 1 2 (by linarith) (by norm_num) (by linarith)]
    have hden : -bCreep t - -2 + (2 - 1) = 3 - bCreep t := by ring
    have hnum : ((-bCreep t) ^ 2 - (-2) ^ 2) / 2 + (2 ^ 2 - 1 ^ 2) / 2 =
        (bCreep t ^ 2 - 1) / 2 := by ring
    rw [hden, hnum, div_div]
  have hmean_bounds : ∀ t : ℕ, -1 / 6 < setMean (S_onesided t) ∧ setMean (S_onesided t) ≤ 0 := by
    intro t
    cases t with
    | zero =>
        have h0 : setMean (S_onesided 0) = 0 := by
          simp only [S_onesided, ↓reduceIte]
          rw [setMean_Icc (-2) 2 (by norm_num)]; norm_num
        rw [h0]; constructor <;> norm_num
    | succ m =>
        rw [hmean_succ m]
        have hbm := bCreep_bounds m
        have hden : 0 < 2 * (3 - bCreep m) := by linarith
        constructor
        · rw [lt_div_iff₀ hden]; nlinarith
        · exact div_nonpos_of_nonpos_of_nonneg (by nlinarith) hden.le
  refine ⟨?_, hS_succ, ?_, hmean_succ, ?_, ?_, ?_, ?_, ?_⟩
  · intro t
    have hbt := bCreep_bounds t
    unfold MAsym qAsym
    have h1 : (1 - bCreep t) - 1 - 1 ≤ 0 := by linarith
    have h2 : (1 / 2 : ℝ) - 1 ≤ 0 := by norm_num
    rw [show (1 : ℝ) - 1 = 0 by ring, max_eq_left h1, max_eq_left h2]
  · intro t
    constructor
    · cases t with
      | zero =>
          intro w hw; simp only [S_onesided, Nat.succ_ne_zero, ↓reduceIte, mem_ofPred_eq] at hw
          simpa [S_onesided] using hw.1
      | succ m =>
          intro w hw; simp only [S_onesided, Nat.succ_ne_zero, ↓reduceIte, mem_ofPred_eq] at hw ⊢
          exact ⟨hw.1, fun j hj => hw.2 j (Nat.lt_succ_of_lt hj)⟩
    · intro heq
      cases t with
      | zero =>
          have h0in : (0 : ℝ) ∈ S_onesided 0 := by simp [S_onesided]
          rw [← heq, hS_succ 0] at h0in
          have hb0 := bCreep_bounds 0
          simp only [mem_union, mem_Icc] at h0in
          rcases h0in with ⟨_, h⟩ | ⟨h, _⟩ <;> linarith
      | succ m =>
          have hlt := bCreep_strictMono (Nat.lt_succ_self m)
          have hbm := bCreep_bounds m
          have hin : -bCreep m ∈ S_onesided (m + 1) := by
            rw [hS_succ m]; left; simp only [mem_Icc]; constructor <;> linarith
          rw [← heq, hS_succ (m + 1)] at hin
          simp only [mem_union, mem_Icc] at hin
          rcases hin with ⟨_, h⟩ | ⟨h, _⟩ <;> linarith
  · intro t
    rw [hmean_succ t, hmean_succ (t + 1)]
    have hbt := bCreep_bounds t
    have hbt1 := bCreep_bounds (t + 1)
    have hlt := bCreep_strictMono (Nat.lt_succ_self t)
    have hd1 : 0 < 2 * (3 - bCreep t) := by linarith
    have hd2 : 0 < 2 * (3 - bCreep (t + 1)) := by linarith
    constructor
    · rw [div_lt_div_iff₀ hd1 hd2]
      have hfac : (bCreep (t + 1) ^ 2 - 1) * (2 * (3 - bCreep t)) -
          (bCreep t ^ 2 - 1) * (2 * (3 - bCreep (t + 1))) =
          2 * (bCreep (t + 1) - bCreep t) *
            (3 * (bCreep (t + 1) + bCreep t) - bCreep t * bCreep (t + 1) - 1) := by ring
      have hp1 : 0 < bCreep (t + 1) - bCreep t := by linarith
      have hp2 : 0 < 3 * (bCreep (t + 1) + bCreep t) - bCreep t * bCreep (t + 1) - 1 := by
        nlinarith
      nlinarith
    · exact div_neg_of_neg_of_pos (by nlinarith) hd1
  · intro t
    have hm := hmean_bounds (t + 1)
    have hbt := bCreep_bounds t
    rw [hS_succ t] at hm ⊢
    simp only [mem_union, mem_Icc, not_or]
    constructor <;> intro h <;> linarith
  · intro t
    have hm := hmean_bounds t
    have hbt := bCreep_bounds t
    simp only [qAsym]
    constructor <;> linarith
  · intro t
    have hm := hmean_bounds t
    have hbt := bCreep_bounds t
    simp only [MAsym, qAsym]
    have h1 : setMean (S_onesided t) - 1 ≤ -1 / 2 := by linarith
    have h2 : (1 - bCreep t) - setMean (S_onesided t) - 1 ≤ -1 / 2 := by linarith
    rw [show (1 / 2 : ℝ) - 1 = -1 / 2 by ring, max_eq_right (max_le h1 h2)]
  · intro K
    have hloss : ∀ t : ℕ, qAsym (bCreep t) 1 .pos - qAsym (bCreep t) 1 .stay = 1 / 2 := fun _ => by
      norm_num [qAsym]
    simp only [hloss, Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring

/-! ## Section 3: Unknown Stage-0 Optimal Value (`d = 2`, `h_0(v, u) = v`) -/

/-- Exact 2-D residual `M₂(v, u) = max(u - v, -u - v, 1/2 - v) = max(|u|, 1/2) - v`. -/
def M₂ (p : ℝ × ℝ) : ℝ :=
  max (max (qClaim 1 p.2 .pos - p.1) (qClaim 1 p.2 .neg - p.1)) (qClaim 1 p.2 .stay - p.1)

lemma M₂_eq (p : ℝ × ℝ) : M₂ p = max |p.2| (1 / 2) - p.1 := by
  unfold M₂ qClaim pay0 land1
  have habs : max (0 + p.2 * 1 - p.1) (0 + p.2 * -1 - p.1) = |p.2| - p.1 := by
    rw [show 0 + p.2 * 1 - p.1 = p.2 - p.1 by ring,
        show 0 + p.2 * -1 - p.1 = -p.2 - p.1 by ring,
        max_sub_sub_right, abs_eq_max_neg]
  rw [habs, show 1 / 2 + p.2 * 0 - p.1 = 1 / 2 - p.1 by ring, max_sub_sub_right]

private lemma integral_max_abs_half :
    ∫ u in (-2 : ℝ)..2, max |u| (1 / 2 : ℝ) = 17 / 4 := by
  have hcont : Continuous (fun u : ℝ => max |u| (1 / 2 : ℝ)) :=
    continuous_abs.max continuous_const
  have hi : ∀ a b : ℝ, IntervalIntegrable (fun u : ℝ => max |u| (1 / 2 : ℝ)) volume a b :=
    fun a b => hcont.intervalIntegrable a b
  have hsplit1 := (intervalIntegral.integral_add_adjacent_intervals
    (hi (-2) (-1 / 2)) (hi (-1 / 2) (1 / 2))).symm
  have hsplit2 := (intervalIntegral.integral_add_adjacent_intervals
    (hi (-2) (1 / 2)) (hi (1 / 2) 2)).symm
  have hI1 : ∫ u in (-2 : ℝ)..(-1 / 2), max |u| (1 / 2 : ℝ) = 15 / 8 := by
    have heq : EqOn (fun u : ℝ => max |u| (1 / 2 : ℝ)) (fun u => -u) (uIcc (-2) (-1 / 2)) := by
      intro u hu
      rw [uIcc_of_le (by norm_num : (-2 : ℝ) ≤ -1 / 2)] at hu
      dsimp only
      rw [abs_of_nonpos (by linarith [hu.2]), max_eq_left (by linarith [hu.2])]
    rw [intervalIntegral.integral_congr heq, intervalIntegral.integral_neg, int_id]
    norm_num
  have hI2 : ∫ u in (-1 / 2 : ℝ)..(1 / 2), max |u| (1 / 2 : ℝ) = 1 / 2 := by
    have heq : EqOn (fun u : ℝ => max |u| (1 / 2 : ℝ)) (fun _ => (1 / 2 : ℝ))
        (uIcc (-1 / 2) (1 / 2)) := by
      intro u hu
      rw [uIcc_of_le (by norm_num : (-1 / 2 : ℝ) ≤ 1 / 2)] at hu
      dsimp only
      have habs : |u| ≤ 1 / 2 := abs_le.mpr ⟨by linarith [hu.1], hu.2⟩
      exact max_eq_right habs
    rw [intervalIntegral.integral_congr heq, intervalIntegral.integral_const]
    norm_num
  have hI3 : ∫ u in (1 / 2 : ℝ)..2, max |u| (1 / 2 : ℝ) = 15 / 8 := by
    have heq : EqOn (fun u : ℝ => max |u| (1 / 2 : ℝ)) (fun u => u) (uIcc (1 / 2) 2) := by
      intro u hu
      rw [uIcc_of_le (by norm_num : (1 / 2 : ℝ) ≤ 2)] at hu
      dsimp only
      rw [abs_of_nonneg (by linarith [hu.1]), max_eq_left hu.1]
    rw [intervalIntegral.integral_congr heq, int_id]
    norm_num
  linarith

/-- Surviving 2-D strip `{p ∈ [0, 3] × [-2, 2] | |M₂ p| ≤ δ}`. -/
def S_2D (δ : ℝ) : Set (ℝ × ℝ) :=
  {p ∈ Icc (0 : ℝ) 3 ×ˢ Icc (-2 : ℝ) 2 | |M₂ p| ≤ δ}

/-- **Theorem 3 (`d = 2` Trap When Stage-0 Optimal Value `h_0(v, u) = v` Is Unknown at Birth):**
    On `K₀ = [0, 3] × [-2, 2]`, `h_0(v, u) = v`, `h_1(y; v, u) = u y`, truth `(1, 1)`:
    For ANY `δ ∈ (0, 1/2)`, the surviving strip `S_2D δ` contains the
    `(δ/2)`-box around `(1, 1)`, has exact 2-D Lebesgue volume `8δ`, and has exact 2-D
    Lebesgue mean **`setMean2D (S_2D δ) = (17/16, 0)`**, which lies **outside `S_2D δ`**, keeps
    strictly unique greedy act `stay`, repeats overclaim `M₂ (17/16, 0) = -9/16 < -δ`, and loses
    `1/2` on every episode forever. -/
theorem unknown_h0_two_weight_trap (δ : ℝ) (hδ0 : 0 < δ) (hδ : δ < 1 / 2) :
    M₂ (1, 1) = 0 ∧
    (∀ p : ℝ × ℝ, |p.1 - 1| ≤ δ / 2 → |p.2 - 1| ≤ δ / 2 → p ∈ S_2D δ) ∧
    (volume (S_2D δ)).toReal = 8 * δ ∧
    setMean2D (S_2D δ) = (17 / 16, 0) ∧
    setMean2D (S_2D δ) ∉ S_2D δ ∧
    (qClaim 1 (setMean2D (S_2D δ)).2 .pos < qClaim 1 (setMean2D (S_2D δ)).2 .stay ∧
     qClaim 1 (setMean2D (S_2D δ)).2 .neg < qClaim 1 (setMean2D (S_2D δ)).2 .stay) ∧
    M₂ (setMean2D (S_2D δ)) = -9 / 16 ∧
    {p ∈ S_2D δ | |M₂ p| ≤ δ} = S_2D δ ∧
    (∀ K : ℕ, ∑ _t ∈ Finset.range K, (qClaim 1 1 .pos - qClaim 1 1 .stay) = (K : ℝ) / 2) := by
  let K₀ : Set (ℝ × ℝ) := Icc 0 3 ×ˢ Icc (-2) 2
  let g : ℝ → ℝ := fun u => max |u| (1 / 2 : ℝ)
  have hsubK : S_2D δ ⊆ K₀ := fun _ h => h.1
  have hg_bounds : ∀ u ∈ Icc (-2 : ℝ) 2, 1 / 2 ≤ g u ∧ g u ≤ 2 := by
    intro u hu
    have habs : |u| ≤ 2 := abs_le.mpr ⟨hu.1, hu.2⟩
    exact ⟨le_max_right _ _, max_le habs (by norm_num)⟩
  have hS₁_char : ∀ p : ℝ × ℝ, p ∈ S_2D δ ↔
      p.2 ∈ Icc (-2 : ℝ) 2 ∧ p.1 ∈ Icc (g p.2 - δ) (g p.2 + δ) := by
    intro p
    simp only [S_2D, mem_ofPred_eq, mem_prod, mem_Icc, M₂_eq]
    constructor
    · rintro ⟨⟨_, hu⟩, hM⟩
      rw [abs_le] at hM
      exact ⟨hu, ⟨by linarith, by linarith⟩⟩
    · rintro ⟨hu, hv⟩
      have hgb := hg_bounds p.2 hu
      refine ⟨⟨⟨by linarith, by linarith⟩, hu⟩, ?_⟩
      rw [abs_le]; constructor <;> linarith
  have hS₁_meas : MeasurableSet (S_2D δ) := by
    have hK : MeasurableSet K₀ := measurableSet_Icc.prod measurableSet_Icc
    have hM : Measurable (fun p : ℝ × ℝ => |M₂ p|) := by
      have : (fun p : ℝ × ℝ => |M₂ p|) = (fun p : ℝ × ℝ => |max |p.2| (1 / 2) - p.1|) := by
        funext p; rw [M₂_eq]
      rw [this]
      exact ((continuous_snd.abs.max continuous_const).sub continuous_fst).abs.measurable
    exact hK.inter (hM measurableSet_Iic)
  have hFubini : ∀ f : ℝ × ℝ → ℝ, Continuous f →
      ∫ p in S_2D δ, f p = ∫ u in (-2 : ℝ)..2, ∫ v in (g u - δ)..(g u + δ), f (v, u) := by
    intro f hf
    rw [← MeasureTheory.integral_indicator hS₁_meas]
    have hint_K : IntegrableOn f K₀ volume := hf.continuousOn.integrableOn_compact
      (isCompact_Icc.prod isCompact_Icc)
    have hint_ind : Integrable ((S_2D δ).indicator f) (volume.prod volume) := by
      rw [← Measure.volume_eq_prod]
      exact (hint_K.mono_set hsubK).integrable_indicator hS₁_meas
    rw [Measure.volume_eq_prod, MeasureTheory.integral_prod_symm _ hint_ind]
    have hslice : ∀ u : ℝ,
        ∫ v : ℝ, (S_2D δ).indicator f (v, u) =
          (Icc (-2 : ℝ) 2).indicator
            (fun u => ∫ v in (g u - δ)..(g u + δ), f (v, u)) u := by
      intro u
      by_cases hu : u ∈ Icc (-2 : ℝ) 2
      · simp only [indicator_of_mem hu]
        have hfun : (fun v => (S_2D δ).indicator f (v, u)) =
            (Icc (g u - δ) (g u + δ)).indicator (fun v => f (v, u)) := by
          funext v
          by_cases hv : v ∈ Icc (g u - δ) (g u + δ)
          · have hp : (v, u) ∈ S_2D δ := (hS₁_char (v, u)).mpr ⟨hu, hv⟩
            simp [indicator_of_mem hp, indicator_of_mem hv]
          · have hp : (v, u) ∉ S_2D δ := fun h => hv ((hS₁_char (v, u)).mp h).2
            simp [indicator_of_notMem hp, indicator_of_notMem hv]
        rw [hfun, MeasureTheory.integral_indicator measurableSet_Icc,
            MeasureTheory.integral_Icc_eq_integral_Ioc,
            ← intervalIntegral.integral_of_le (by linarith)]
      · simp only [indicator_of_notMem hu]
        have hfun : ∀ v, (S_2D δ).indicator f (v, u) = 0 := fun v => by
          have hp : (v, u) ∉ S_2D δ := fun h => hu ((hS₁_char (v, u)).mp h).1
          simp [indicator_of_notMem hp]
        simp_rw [hfun, integral_zero]
    simp_rw [hslice]
    rw [MeasureTheory.integral_indicator measurableSet_Icc,
        MeasureTheory.integral_Icc_eq_integral_Ioc,
        ← intervalIntegral.integral_of_le (by norm_num : (-2 : ℝ) ≤ 2)]
  have hvol : (volume (S_2D δ)).toReal = 8 * δ := by
    have h1 : ∫ p in S_2D δ, (1 : ℝ) = (volume (S_2D δ)).toReal := by
      simp [Measure.real]
    rw [← h1, hFubini (fun _ => (1 : ℝ)) continuous_const]
    simp only [intervalIntegral.integral_const, smul_eq_mul, mul_one]
    have hsub : ∀ u : ℝ, g u + δ - (g u - δ) = 2 * δ := fun _ => by ring
    simp_rw [hsub]
    rw [intervalIntegral.integral_const]; norm_num; ring
  have hint_v : ∫ p in S_2D δ, p.1 = 17 * δ / 2 := by
    rw [hFubini Prod.fst continuous_fst]
    have hinner : ∀ u : ℝ, ∫ v in (g u - δ)..(g u + δ), v = (2 * δ) * g u := fun u => by
      rw [int_id]; ring
    simp_rw [hinner]
    rw [intervalIntegral.integral_const_mul,
        show ∫ u in (-2 : ℝ)..2, g u = 17 / 4 from integral_max_abs_half]
    ring
  have hint_u : ∫ p in S_2D δ, p.2 = 0 := by
    rw [hFubini Prod.snd continuous_snd]
    have hinner : ∀ u : ℝ, ∫ _v in (g u - δ)..(g u + δ), u = (2 * δ) * u := fun u => by
      rw [intervalIntegral.integral_const, smul_eq_mul]; ring
    simp_rw [hinner]
    rw [intervalIntegral.integral_const_mul, int_id]
    norm_num
  have hmean2D : setMean2D (S_2D δ) = (17 / 16, 0) := by
    unfold setMean2D
    rw [hint_v, hint_u, hvol]
    apply Prod.ext
    · dsimp only; field_simp [hδ0.ne']; ring
    · dsimp only; exact zero_div _
  have hnot : setMean2D (S_2D δ) ∉ S_2D δ := by
    rw [hmean2D, hS₁_char]; intro h
    have hg0 : g 0 = 1 / 2 := by norm_num [g]
    rw [hg0] at h; linarith [h.2.2]
  refine ⟨by rw [M₂_eq]; norm_num, ?_, hvol, hmean2D, hnot, ?_, ?_, ?_, ?_⟩
  · intro p hp1 hp2
    rw [abs_le] at hp1 hp2
    rw [hS₁_char]
    have hgp : g p.2 = p.2 := by
      dsimp only [g]
      rw [abs_of_nonneg (by linarith), max_eq_left (by linarith)]
    rw [hgp]; constructor <;> constructor <;> linarith
  · rw [hmean2D]; exact stay_strictly_greedy 1 0 zero_lt_one (by norm_num)
  · rw [hmean2D, M₂_eq]; norm_num
  · ext p; simp only [mem_ofPred_eq, S_2D]; tauto
  · intro K
    have hloss : qClaim 1 1 .pos - qClaim 1 1 .stay = 1 / 2 := by
      norm_num [qClaim, pay0, land1]
    simp only [hloss, Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring

end OverclaimCentreTrap
end

#print axioms OverclaimCentreTrap.one_place_centre_trap
#print axioms OverclaimCentreTrap.creeping_tol_centre_trap
#print axioms OverclaimCentreTrap.creeping_onesided_centre_trap
#print axioms OverclaimCentreTrap.unknown_h0_two_weight_trap
