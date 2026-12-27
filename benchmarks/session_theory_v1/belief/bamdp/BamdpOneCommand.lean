import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.CondexpL2
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic

/-!
# Neither how the body carries on nor how it answers is known

`x' = A x + a B`, pay `c · x' - a² / 2`, `n` turns from rest, one command `a`, any number of places. BOTH `A` and `B` are
unknown, under any prior with the second moments used; the moves have no chance. A way of acting may heed all it has seen (`Heeds`).

`echo i = A^i B` is what a unit push does `i` turns on, and `worth t = Σ_j c (t+j) · echo j` what a unit push at turn `t`
brings to the end: the push the agent would make were it told the body.

* `account`: a turn brings half the square of what the agent then makes of `worth`, less half the square of what it leans from that.
* `news`: the mean square of what is made of a thing grows by just the squares of the changes in it. So in this body a look is priced by how
  much it changes the acts the agent will want.
* `at_most`: no way of acting brings more than `best = 1/2 Σ_t E (E[worth t | echo 0 .. echo (t-1)])²`.
* `nearly`: a first push that isn't nought, and after it at each turn the mean of `worth` given what was seen, falls short by at most
  `ε² / 2` in the whole life, however long and however unstable the body. One push shows by turn `t` all that any course could have shown.

Astra's result. Lived: scalar `A`, `B` standard normal, four turns, the last place paid, two million lives: 1.4975 ± .0030 against 1.4988 by the
formula. Putting the mean of `A` in its place brings .999: how unsure the weights are matters even for plain use.

Limits. FROM REST: elsewhere carry and answer come mixed in one landing. With `A`, `B` standard normal, two turns and the last place paid,
the best is .5 from rest and nought from `x = 1`. No bound on the body: with a Gaussian `A` and a long life `best` is made by a few lives that
blow up (20 turns: 3e18, while 98.8% of lives lose), so the promise is one for a mean no life feels, unless the prior keeps `|A^i|` bounded.
With noise a push of `ε` tells little, and plain use after it can die out; a push must have a size. The price of a look needs linear moves, linear pay and
a square cost: in general news is worth what the old course would lose by not heeding it.
One command: with more, one landing doesn't show all, and the order of pushes matters. The pay is linear in the place and the body starts
at rest. No chance in the moves. The mean of `worth` is a polynomial moment of the belief, of a degree that grows with the turns left:
closed for a Gaussian belief but dear for long lives.
-/

namespace BamdpOneCommand

open MeasureTheory Finset Matrix

variable {Ω d : Type*} [m0 : MeasurableSpace Ω] [Fintype d] [DecidableEq d] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-! ### One turn, any unknown -/

/-- **What a turn brings.** `q` is what a push brings to the end, `𝓕` what is known. -/
theorem account {𝓕 : MeasurableSpace Ω} (h𝓕 : 𝓕 ≤ m0) {q a : Ω → ℝ} (hq : MemLp q 2 μ) (ha : MemLp a 2 μ)
    (ma : StronglyMeasurable[𝓕] a) :
    ∫ ω, (q ω * a ω - a ω ^ 2 / 2) ∂μ
      = (∫ ω, (μ[q | 𝓕]) ω ^ 2 ∂μ) / 2 - (∫ ω, (a ω - (μ[q | 𝓕]) ω) ^ 2 ∂μ) / 2 := by
  have hm : MemLp (μ[q | 𝓕]) 2 μ := hq.condExp one_le_two
  have iqa : Integrable (q * a) μ := hq.integrable_mul ha
  have ima : Integrable (μ[q | 𝓕] * a) μ := hm.integrable_mul ha
  have e : ∫ ω, q ω * a ω ∂μ = ∫ ω, (μ[q | 𝓕]) ω * a ω ∂μ := by
    have := integral_condExp (μ := μ) h𝓕 (f := q * a)
    rw [show ∫ ω, q ω * a ω ∂μ = ∫ ω, (q * a) ω ∂μ from rfl, ← this]
    exact integral_congr_ae (condExp_mul_of_stronglyMeasurable_right ma iqa (hq.integrable (by norm_num)))
  have x : ∀ ω, (a ω - (μ[q | 𝓕]) ω) ^ 2 = a ω ^ 2 - 2 * ((μ[q | 𝓕]) ω * a ω) + (μ[q | 𝓕]) ω ^ 2 := fun ω => by ring
  have i1 : Integrable (fun ω => a ω ^ 2) μ := ha.integrable_sq
  have i2 : Integrable (fun ω => 2 * ((μ[q | 𝓕]) ω * a ω)) μ := ima.const_mul 2
  have i3 : Integrable (fun ω => (μ[q | 𝓕]) ω ^ 2) μ := hm.integrable_sq
  have i12 : Integrable (fun ω => a ω ^ 2 - 2 * ((μ[q | 𝓕]) ω * a ω)) μ := i1.sub i2
  simp only [x]
  rw [integral_add i12 i3, integral_sub i1 i2, integral_const_mul,
    integral_sub (show Integrable (fun ω => q ω * a ω) μ from iqa) (i1.div_const 2), e, integral_div]
  ring

/-- **What news is worth.** What is made of `q` spreads by just as much as it changes. -/
theorem news {𝓕 𝓖 : MeasurableSpace Ω} (h : 𝓕 ≤ 𝓖) (h𝓖 : 𝓖 ≤ m0) {q : Ω → ℝ} (hq : MemLp q 2 μ) :
    ∫ ω, (μ[q | 𝓖]) ω ^ 2 ∂μ
      = ∫ ω, (μ[q | 𝓕]) ω ^ 2 ∂μ + ∫ ω, ((μ[q | 𝓖]) ω - (μ[q | 𝓕]) ω) ^ 2 ∂μ := by
  have hF : MemLp (μ[q | 𝓕]) 2 μ := hq.condExp one_le_two
  have hG : MemLp (μ[q | 𝓖]) 2 μ := hq.condExp one_le_two
  have a1 := account (m0 := m0) (h.trans h𝓖) hG hF stronglyMeasurable_condExp
  have t : (μ[μ[q | 𝓖] | 𝓕]) =ᵐ[μ] μ[q | 𝓕] := condExp_condExp_of_le h h𝓖
  have t1 : ∫ ω, (μ[μ[q | 𝓖] | 𝓕]) ω ^ 2 ∂μ = ∫ ω, (μ[q | 𝓕]) ω ^ 2 ∂μ :=
    integral_congr_ae (by filter_upwards [t] with ω hω; rw [hω])
  have t2 : ∫ ω, ((μ[q | 𝓕]) ω - (μ[μ[q | 𝓖] | 𝓕]) ω) ^ 2 ∂μ = 0 := by
    rw [integral_congr_ae (g := fun _ => (0 : ℝ)) (by filter_upwards [t] with ω hω; rw [hω]; simp)]; simp
  have i : Integrable (fun ω => (μ[q | 𝓖]) ω * (μ[q | 𝓕]) ω) μ := hG.integrable_mul hF
  have iF := hF.integrable_sq
  have iG := hG.integrable_sq
  rw [t1, t2, integral_sub i (iF.div_const 2), integral_div] at a1
  have x : ∀ ω, ((μ[q | 𝓖]) ω - (μ[q | 𝓕]) ω) ^ 2
      = (μ[q | 𝓖]) ω ^ 2 - 2 * ((μ[q | 𝓖]) ω * (μ[q | 𝓕]) ω) + (μ[q | 𝓕]) ω ^ 2 := fun ω => by ring
  have i12 : Integrable (fun ω => (μ[q | 𝓖]) ω ^ 2 - 2 * ((μ[q | 𝓖]) ω * (μ[q | 𝓕]) ω)) μ := iG.sub (i.const_mul 2)
  simp only [x]
  rw [integral_add i12 iF, integral_sub iG (i.const_mul 2), integral_const_mul]
  linarith

/-! ### The body -/

variable (A : Ω → Matrix d d ℝ) (B : Ω → d → ℝ) (c : ℕ → d → ℝ) (a : ℕ → Ω → ℝ)

/-- What a unit push does `i` turns on. -/
def echo (i : ℕ) (ω : Ω) : d → ℝ := (A ω ^ i) *ᵥ B ω

/-- Where the body is, from rest. -/
def place : ℕ → Ω → d → ℝ
  | 0, _ => 0
  | t + 1, ω => A ω *ᵥ place t ω + a t ω • B ω

/-- What has been seen by turn `t`. -/
@[instance_reducible] def seen (t : ℕ) : MeasurableSpace Ω := ⨆ s ≤ t, MeasurableSpace.comap (place A B a s) inferInstance

/-- What the first `t` echoes would tell. -/
@[instance_reducible] def echoes (t : ℕ) : MeasurableSpace Ω := ⨆ i < t, MeasurableSpace.comap (echo A B i) inferInstance

/-- Each act goes by what has been seen. -/
def Heeds : Prop := ∀ t, Measurable[seen A B a t] (a t)

/-- What a push at turn `t` brings to the end of `n` turns. -/
def worth (n t : ℕ) (ω : Ω) : ℝ := ∑ j ∈ range (n - t), c (t + j) ⬝ᵥ echo A B j ω

/-- What a life brings. -/
noncomputable def pay (n : ℕ) (ω : Ω) : ℝ := ∑ t ∈ range n, (c t ⬝ᵥ place A B a (t + 1) ω - a t ω ^ 2 / 2)

variable {A B c a}

omit m0 in
lemma place_eq (t : ℕ) (ω : Ω) : place A B a t ω = ∑ i ∈ range t, a (t - 1 - i) ω • echo A B i ω := by
  induction t with
  | zero => simp [place]
  | succ t ih =>
    rw [place, ih, sum_range_succ', mulVec_sum]
    congr 1
    · refine sum_congr rfl fun i _ => ?_
      have : t + 1 - 1 - (i + 1) = t - 1 - i := by omega
      rw [this, mulVec_smul, echo, mulVec_mulVec, ← pow_succ', echo]
    · simp [echo]

omit m0 in
/-- The whole pay is what each push brings to the end, less its cost. -/
lemma pay_eq (n : ℕ) (ω : Ω) :
    pay A B c a n ω = ∑ t ∈ range n, (worth A B c n t ω * a t ω - a t ω ^ 2 / 2) := by
  simp only [pay, sum_sub_distrib]
  congr 1
  have := sum_range_diag_flip n fun s j => a s ω * (c (s + j) ⬝ᵥ echo A B j ω)
  simp only [worth, sum_mul]
  rw [sum_congr rfl fun t _ => sum_congr rfl fun j _ => mul_comm _ _, ← this]
  refine sum_congr rfl fun t _ => ?_
  rw [place_eq, dotProduct_sum, ← sum_range_reflect]
  refine sum_congr rfl fun i hi => ?_
  have h := mem_range.1 hi
  have e1 : t + 1 - 1 - (t + 1 - 1 - i) = i := by omega
  have e2 : i + (t - i) = t := by omega
  have e3 : t + 1 - 1 - i = t - i := by omega
  rw [e1, e2, e3, dotProduct_smul, smul_eq_mul]

omit m0 in
lemma echoes_mono {s t : ℕ} (h : s ≤ t) : echoes A B s ≤ echoes A B t :=
  iSup₂_le fun i hi => le_iSup₂_of_le i (hi.trans_le h) le_rfl

omit m0 [DecidableEq d] in
lemma seen_mono {s t : ℕ} (h : s ≤ t) : seen A B a s ≤ seen A B a t :=
  iSup₂_le fun i hi => le_iSup₂_of_le i (hi.trans h) le_rfl

omit m0 in
lemma echo_meas {i t : ℕ} (h : i < t) : Measurable[echoes A B t] (echo A B i) :=
  Measurable.mono (comap_measurable _) (le_iSup₂_of_le i h le_rfl) le_rfl

omit m0 [DecidableEq d] in
lemma place_meas {s t : ℕ} (h : s ≤ t) : Measurable[seen A B a t] (place A B a s) :=
  Measurable.mono (comap_measurable _) (le_iSup₂_of_le s h le_rfl) le_rfl

omit m0 in
/-- **No course shows more than the echoes would.** -/
lemma seen_le (h : Heeds A B a) (t : ℕ) : seen A B a t ≤ echoes A B t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    refine iSup₂_le fun s hs => Measurable.comap_le ?_
    have : place A B a s = fun ω => ∑ i ∈ range s, a (s - 1 - i) ω • echo A B i ω := funext (place_eq s)
    rw [this]
    refine Finset.measurable_sum _ fun i hi => ?_
    have := mem_range.1 hi
    exact (((h _).mono (ih _ (by omega)) le_rfl).mono (echoes_mono (by omega)) le_rfl).smul (echo_meas (by omega))

omit m0 in
/-- **One push shows them all**, whatever is done after it. -/
lemma le_seen {ε : ℝ} (hε : ε ≠ 0) (h0 : ∀ ω, a 0 ω = ε) (h : ∀ t, Measurable[echoes A B t] (a t)) (t : ℕ) :
    echoes A B t ≤ seen A B a t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    refine iSup₂_le fun i hi => Measurable.comap_le ?_
    have e : echo A B i = fun ω => ε⁻¹ • (place A B a (i + 1) ω - ∑ j ∈ range i, a (i - j) ω • echo A B j ω) := by
      funext ω
      have := place_eq (A := A) (B := B) (a := a) (i + 1) ω
      rw [sum_range_succ] at this
      simp only [Nat.add_sub_cancel, Nat.sub_self, h0] at this
      rw [this, add_sub_cancel_left, smul_smul, inv_mul_cancel₀ hε, one_smul]
    rw [e]
    refine ((place_meas (A := A) (B := B) (a := a) (s := i + 1) (t := t) (by omega)).sub (Finset.measurable_sum _ fun j hj => ?_)).const_smul ε⁻¹
    have := mem_range.1 hj
    have k := (ih i hi).trans (seen_mono (a := a) hi.le)
    exact ((h (i - j)).mono ((echoes_mono (by omega)).trans k) le_rfl).smul ((echo_meas this).mono k le_rfl)

/-! ### The best there is -/

variable (μ A B c) in
/-- The least upper bound. -/
noncomputable def best (n : ℕ) : ℝ := (∑ t ∈ range n, ∫ ω, (μ[worth A B c n t | echoes A B t]) ω ^ 2 ∂μ) / 2

/-- The prior has the second moments used. -/
def Tame (μ : Measure Ω) (A : Ω → Matrix d d ℝ) (B : Ω → d → ℝ) : Prop :=
  ∀ i j, Measurable (fun ω => echo A B i ω j) ∧ MemLp (fun ω => echo A B i ω j) 2 μ

omit [IsProbabilityMeasure μ] in
lemma Tame.worth (h : Tame μ A B) (n t : ℕ) : MemLp (worth A B c n t) 2 μ := by
  unfold BamdpOneCommand.worth
  exact memLp_finsetSum _ fun j _ => memLp_finsetSum _ fun i _ => (h j i).2.const_mul _

omit [IsProbabilityMeasure μ] in
lemma Tame.le (h : Tame μ A B) (t : ℕ) : echoes A B t ≤ m0 :=
  iSup₂_le fun i _ => Measurable.comap_le (measurable_pi_iff.2 fun j => (h i j).1)

/-- What a life that goes by the echoes brings. -/
lemma life (h : Tame μ A B) (n : ℕ) (ha : ∀ t, Measurable[echoes A B t] (a t)) (h2 : ∀ t < n, MemLp (a t) 2 μ) :
    ∫ ω, pay A B c a n ω ∂μ
      = best μ A B c n - (∑ t ∈ range n, ∫ ω, (a t ω - (μ[worth A B c n t | echoes A B t]) ω) ^ 2 ∂μ) / 2 := by
  simp only [pay_eq]
  rw [integral_finsetSum]
  · rw [sum_congr rfl fun t ht => account (h.le t) (h.worth n t) (h2 t (mem_range.1 ht)) (ha t).stronglyMeasurable, best, sum_sub_distrib,
      sum_div, sum_div]
  · exact fun t ht => ((h.worth n t).integrable_mul (h2 t (mem_range.1 ht))).sub
      ((h2 t (mem_range.1 ht)).integrable_sq.div_const 2)

/-- **No way of acting brings more**, whatever it heeds. (One whose pay has no mean is given nought by Lean; it is
minus infinity in truth, as `q a - a² / 2 ≤ q² - a² / 4`.) -/
theorem at_most (h : Tame μ A B) (n : ℕ) (ha : Heeds A B a) : ∫ ω, pay A B c a n ω ∂μ ≤ best μ A B c n := by
  have me : ∀ t, Measurable[echoes A B t] (a t) := fun t => (ha t).mono (seen_le ha t) le_rfl
  by_cases i : Integrable (pay A B c a n) μ
  · have h2 : ∀ t < n, MemLp (a t) 2 μ := fun t ht => by
      have am : AEStronglyMeasurable (a t) μ := ((me t).mono (h.le t) le_rfl).aestronglyMeasurable
      rw [memLp_two_iff_integrable_sq am]
      have ub : Integrable (fun ω => 4 * (∑ s ∈ range n, worth A B c n s ω ^ 2 - pay A B c a n ω)) μ :=
        ((integrable_finsetSum _ fun s _ => (h.worth n s).integrable_sq).sub i).const_mul 4
      refine ub.mono' (am.pow 2) (Filter.Eventually.of_forall fun ω => ?_)
      rw [Real.norm_of_nonneg (sq_nonneg _), pay_eq, ← sum_sub_distrib]
      have all : ∀ s ∈ range n, a s ω ^ 2 / 4 ≤ worth A B c n s ω ^ 2 - (worth A B c n s ω * a s ω - a s ω ^ 2 / 2) :=
        fun s _ => by nlinarith [sq_nonneg (worth A B c n s ω - a s ω / 2)]
      have one := single_le_sum (f := fun s => a s ω ^ 2 / 4) (fun s _ => by positivity) (mem_range.2 ht)
      have := one.trans (sum_le_sum all)
      linarith
    rw [life h n me h2]
    have : 0 ≤ ∑ t ∈ range n, ∫ ω, (a t ω - (μ[worth A B c n t | echoes A B t]) ω) ^ 2 ∂μ :=
      sum_nonneg fun t _ => integral_nonneg fun ω => sq_nonneg _
    linarith
  · rw [integral_undef i, best]
    have : 0 ≤ ∑ t ∈ range n, ∫ ω, (μ[worth A B c n t | echoes A B t]) ω ^ 2 ∂μ :=
      sum_nonneg fun t _ => integral_nonneg fun ω => sq_nonneg _
    linarith

/-- **One push, then what is best by what was seen, comes within `ε² / 2` of it.** -/
theorem nearly (h : Tame μ A B) (n : ℕ) {ε : ℝ} (hε : ε ≠ 0) :
    ∃ a : ℕ → Ω → ℝ, Heeds A B a ∧ (∀ t, MemLp (a t) 2 μ) ∧ (∀ t, t ≠ 0 → a t = μ[worth A B c n t | seen A B a t]) ∧
      best μ A B c n - ε ^ 2 / 2 ≤ ∫ ω, pay A B c a n ω ∂μ := by
  set κ := ∫ ω, worth A B c n 0 ω ∂μ with hκ
  set a₀ : ℝ := if κ = 0 then ε else κ with ha₀
  have a₀0 : a₀ ≠ 0 := by rw [ha₀]; split_ifs with q <;> assumption
  have a₀1 : (a₀ - κ) ^ 2 ≤ ε ^ 2 := by
    rw [ha₀]; split_ifs with q
    · rw [q, sub_zero]
    · rw [sub_self]; nlinarith [sq_nonneg ε]
  set a : ℕ → Ω → ℝ := fun t => if t = 0 then fun _ => a₀ else μ[worth A B c n t | echoes A B t] with ha
  have az : a 0 = fun _ => a₀ := by simp [ha]
  have as : ∀ t, t ≠ 0 → a t = μ[worth A B c n t | echoes A B t] := fun t ht => by simp [ha, ht]
  have ma : ∀ t, Measurable[echoes A B t] (a t) := fun t => by
    rcases eq_or_ne t 0 with rfl | ht
    · rw [az]; exact measurable_const
    · rw [as t ht]; exact stronglyMeasurable_condExp.measurable
  have a2 : ∀ t, MemLp (a t) 2 μ := fun t => by
    rcases eq_or_ne t 0 with rfl | ht
    · rw [az]; exact memLp_const _
    · rw [as t ht]; exact (h.worth n t).condExp one_le_two
  have ge := le_seen a₀0 (fun ω => congrFun az ω) ma
  have hh : Heeds A B a := fun t => (ma t).mono (ge t) le_rfl
  have eq : ∀ t, seen A B a t = echoes A B t := fun t => le_antisymm (seen_le hh t) (ge t)
  refine ⟨a, hh, a2, fun t ht => by rw [eq, as t ht], ?_⟩
  rw [life h n ma fun t _ => a2 t]
  have e0 : echoes A B 0 = ⊥ := by simp [echoes]
  have one : ∀ t, ∫ ω, (a t ω - (μ[worth A B c n t | echoes A B t]) ω) ^ 2 ∂μ = if t = 0 then (a₀ - κ) ^ 2 else 0 := by
    intro t
    split_ifs with ht
    · subst ht
      rw [az, e0, condExp_bot]
      simp [hκ]
    · rw [as t ht]; simp
  have : ∑ t ∈ range n, ∫ ω, (a t ω - (μ[worth A B c n t | echoes A B t]) ω) ^ 2 ∂μ ≤ ε ^ 2 := by
    simp only [one, sum_ite_eq']
    split_ifs
    · exact a₀1
    · positivity
  linarith

end BamdpOneCommand

#print axioms BamdpOneCommand.account
#print axioms BamdpOneCommand.news
#print axioms BamdpOneCommand.at_most
#print axioms BamdpOneCommand.nearly
