import BamdpPracticeRough

/-!
# From errors in a forecast to errors in a price

`BamdpPracticeRough` prices errors as a factor `ρ` and an amount `ε` on the price of a stretch of practice. Here they are derived from errors of the forecast itself. `A` is a skill under the
belief that counts as right, `M` a forecast of the same skill, `B` the largest loss of a practice, `β` the discount, `N` the number of episodes.

`Forecasts e η M A h`: after `h` and after whatever may follow it, the forecast of the *next* practice is off by at most `e` in its mean loss and by at most `η` in the law of what it shows,
in total variation (`Close`).

* `stretch_forecast`: a stretch that costs `x` per practice by the forecast costs at most `x + slack`, `slack = e + β η B / (1 - β)`, whatever it stops on.
* `price_forecast`: the price is off by at most `slack`.
* `fresh_forecast`, `commits_forecast`: an agent that starts stretches within `ρ` and `ε` of the least price by its forecasts, and keeps to each until the stretch's own rule ends it, is within
  `ρ` and `ε + (1 + ρ) slack` of the least true price, with no debt. It may fit its forecasts anew whenever a stretch starts, not in the middle of one.
* `forecast_const`: over `N` episodes this adds `2 (e + η N B)` per episode to the `ε` of `rough_const`.

So an error in the mean loss of the next practice counts once. An error in the law of what it shows counts `N` times. That is not slack in the proof:
* `half_price`: a skill loses 1 per practice until a break-through, which each practice brings with chance `1 / N`. A forecast without it has every mean loss right and is off by `1 / N` in law.
  It says 1, the true price is at most `1 / 2`, and with chance at least `1 - n / N` the first `n` practices show nothing against the forecast. `breaks_price` has it for every chance `p` and `β`.

What it does not say.
* How to get such a forecast. By `half_price`, `n` practices without a break-through hardly move the odds between chance 0 and chance `1 / N` while `n` is small against `N`. The price then rests on the prior.
* `A` is a belief or a law, not the one course that comes true. The skills are independent under it, and practice of one leaves the others as they are, as in the files before.
* The error in mean is meant after every history, not along the mean course.
* `η` is the largest error in the mean of a function of the outcome with values in [0, 1], which is the total variation. That it is enough to ask this for sets of outcomes is not in Lean.
* `M` is a forecast over the same histories as `A`. One that was fitted anew after `H` has to be read as one that holds `H` possible.
* No claim that anything here is new.
-/

open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice

namespace Skill
variable {E F O : Type*} [MeasurableSpace E] [MeasurableSpace F] [MeasurableSpace O] {B : ℝ}

/-- The outcomes `h` have positive chance. -/
def Alive (A : Skill E O B) (h : List O) : Prop := A.law.real (A.at_ h) ≠ 0

/-- After `h`, the forecast `M` of the next practice is off by at most `e` in its mean loss and by at most `η` in the law of what it shows, in total variation: `η` bounds the error
in the mean of every function of the outcome with values between 0 and 1. -/
structure Close (e η : ℝ) (M : Skill F O B) (A : Skill E O B) (h : List O) : Prop where
  mean : |M.avg h (M.loss h.length) - A.avg h (A.loss h.length)| ≤ e
  law : ∀ φ : O → ℝ, (∀ o, 0 ≤ φ o ∧ φ o ≤ 1) → |M.avg h (fun w => φ (M.out h.length w)) - A.avg h (fun w => φ (A.out h.length w))| ≤ η

/-- The same after `h` and after everything that may follow it. Histories that one of the two holds impossible are left out. -/
def Forecasts (e η : ℝ) (M : Skill F O B) (A : Skill E O B) (h : List O) : Prop :=
  ∀ h', h <:+ h' → M.Alive h' → A.Alive h' → Close e η M A h'

/-- What a forecast error costs per practice. -/
noncomputable def slack (β B e η : ℝ) : ℝ := e + β * (η * (B / (1 - β)))

variable {M : Skill F O B} {A : Skill E O B} {β e η x : ℝ} {h : List O}

lemma Close.symm (hc : Close e η M A h) : Close e η A M h :=
  ⟨by rw [abs_sub_comm]; exact hc.mean, fun φ hφ => by rw [abs_sub_comm]; exact hc.law φ hφ⟩
lemma Forecasts.symm (hf : Forecasts e η M A h) : Forecasts e η A M h := fun h' hs h1 h2 => (hf h' hs h2 h1).symm
lemma Forecasts.cons (hf : Forecasts e η M A h) (o : O) : Forecasts e η M A (o :: h) := fun h' hs => hf h' ((List.suffix_cons o h).trans hs)

variable [MeasurableSingletonClass O] [Countable O]

/-- Only outcomes of positive chance matter. -/
lemma avg_le_alive {f g : E → ℝ} (hf : Nice f) (hg : Nice g) (h1 : ∀ w, A.Alive (A.out h.length w :: h) → f w ≤ g w) : A.avg h f ≤ A.avg h g := by
  refine mul_le_mul_of_nonneg_left (integral_mono_ae hf.int hg.int ?_) (inv_nonneg.2 measureReal_nonneg)
  have h2 : A.law (⋃ o : {o : O // ¬ A.Alive (o :: h)}, A.at_ (o.1 :: h)) = 0 := measure_iUnion_null fun o => by
    have := o.2; rw [Alive, not_not] at this; exact (measureReal_eq_zero_iff).1 this
  rw [EventuallyLE, ae_restrict_iff' (at_meas h)]
  filter_upwards [measure_eq_zero_iff_ae_notMem.1 h2] with w hw hw1
  refine h1 w (by_contra fun h3 => hw (Set.mem_iUnion.2 ⟨⟨_, h3⟩, hw1, rfl⟩))

lemma nice_out {φ : O → ℝ} {C : ℝ} (hφ : ∀ o, |φ o| ≤ C) (k : ℕ) : Nice fun w => φ (A.out k w) :=
  ⟨(measurable_of_countable φ).comp (A.out_meas k), C, fun _ => hφ _⟩
lemma nice_loss (k : ℕ) : Nice (A.loss k) := ⟨A.loss_meas k, B, fun w => by rw [abs_of_nonneg (A.loss_nonneg k w)]; exact A.loss_le k w⟩

lemma next_split {φ : List O → ℝ} {C : ℝ} (hφ : ∀ h, |φ h| ≤ C) (ha : A.Alive h) :
    A.next β φ x h = A.avg h (A.loss h.length) - x + β * A.avg h fun w => φ (A.out h.length w :: h) := by
  have h1 := nice_loss (A := A) h.length
  have h2 := nice_out (A := A) (φ := fun o => φ (o :: h)) (fun o => hφ _) h.length
  have h3 := avg_one (A := A) ha x
  rw [avg] at h3
  rw [next, avg, avg, avg, integral_add (h1.sub (Nice.const x)).int (h2.smul β).int, integral_sub h1.int (Nice.const x).int, integral_const_mul, mul_add, mul_sub, h3]
  ring

lemma avg_scale {f : E → ℝ} (hf : Nice f) (ha : A.Alive h) (c a : ℝ) : A.avg h (fun w => c * (f w - a)) = c * (A.avg h f - a) := by
  have h3 := avg_one (A := A) ha a
  rw [avg] at h3
  rw [avg, avg, integral_const_mul, integral_sub hf.int (Nice.const a).int, mul_left_comm, mul_sub _ _ (∫ _ in _, a ∂_), h3]

/-- Error in the mean of a function of the outcome, from the total variation. -/
lemma Close.range (hc : Close e η M A h) {φ : O → ℝ} {a R : ℝ} (hR : 0 < R) (hφ : ∀ o, a ≤ φ o ∧ φ o ≤ a + R) (hM : M.Alive h) (hA : A.Alive h) :
    A.avg h (fun w => φ (A.out h.length w)) ≤ M.avg h (fun w => φ (M.out h.length w)) + η * R := by
  have h1 := hc.law (fun o => R⁻¹ * (φ o - a)) fun o => ⟨mul_nonneg (inv_nonneg.2 hR.le) (by linarith [(hφ o).1]), by rw [inv_mul_le_iff₀ hR]; linarith [(hφ o).2]⟩
  have hb : ∀ o, |φ o| ≤ |a| + R := fun o => by
    rw [abs_le]; constructor <;> linarith [(hφ o).1, (hφ o).2, neg_abs_le a, le_abs_self a]
  rw [avg_scale (nice_out hb _) hA, avg_scale (nice_out hb _) hM, ← mul_sub, abs_le] at h1
  have h5 := mul_le_mul_of_nonneg_left h1.1 hR.le
  rw [mul_inv_cancel_left₀ hR.ne'] at h5
  linarith

section
variable (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B)
include h0 h1 hB

lemma time_le (S : ℕ → List O → Prop) (n : ℕ) (h : List O) : A.stretch β (fun _ _ => 1) S n h ≤ 1 / (1 - β) :=
  (le_abs_self _).trans (stretch_abs h0 h1 zero_le_one (fun _ => measurable_const) (fun _ _ => by simp) n h)

lemma loss_le_time (S : ℕ → List O → Prop) (n : ℕ) (h : List O) : A.stretch β A.loss S n h ≤ B * A.stretch β (fun _ _ => 1) S n h := by
  induction n generalizing h with
  | zero => simp [stretch]
  | succ n ih =>
    have h2 := stretch_nice (A := A) (S := S) h0 hB A.loss_meas (fun k w => by rw [abs_of_nonneg (A.loss_nonneg k w)]; exact A.loss_le k w) n h
    have h3 := stretch_nice (A := A) (S := S) (f := fun _ _ => 1) h0 zero_le_one (fun _ => measurable_const) (fun _ _ => by simp) n h
    have h4 := avg_le (A := A) h2 (h3.smul B) le_rfl (fun w => by
      have := mul_le_mul_of_nonneg_left (ih (A.out h.length w :: h)) h0
      have := A.loss_le h.length w
      split_ifs <;> linarith) h
    have h5 : A.avg h (fun w => B * (1 + β * (if S n (A.out h.length w :: h) then A.stretch β (fun _ _ => 1) S n (A.out h.length w :: h) else 0))) =
        B * A.stretch β (fun _ _ => 1) S (n + 1) h := by
      rw [stretch, avg, avg, integral_const_mul, mul_left_comm]
    rw [h5, add_zero] at h4; exact h4

/-- Loss minus `x` per practice stays in a range of length `B / (1 - β)`, wherever the stretch stops. -/
lemma value_mem (hx : 0 ≤ x) (hxB : x ≤ B) (S : ℕ → List O → Prop) (n : ℕ) (h : List O) :
    -(x / (1 - β)) ≤ A.stretch β A.loss S n h - x * A.stretch β (fun _ _ => 1) S n h ∧
      A.stretch β A.loss S n h - x * A.stretch β (fun _ _ => 1) S n h ≤ -(x / (1 - β)) + B / (1 - β) := by
  have h2 := time_le (A := A) h0 h1 hB S n h
  have h3 := loss_le_time (A := A) h0 h1 hB S n h
  have h4 := stretch_nonneg (A := A) (S := S) h0 hB A.loss_meas (fun k w => ⟨A.loss_nonneg k w, A.loss_le k w⟩) n h
  have h5 := mul_le_mul_of_nonneg_left h2 hx
  have h6 := mul_le_mul_of_nonneg_left h2 (sub_nonneg.2 hxB)
  rw [mul_one_div] at h5 h6
  rw [sub_div] at h6
  constructor <;> nlinarith

/-- The heart of it: whatever a stretch stops on, if the forecast says that it costs `x` per practice, it costs at most `x + slack`. -/
theorem stretch_forecast (he : 0 ≤ e) (hη : 0 ≤ η) (hx : 0 ≤ x) (hxB : x ≤ B) (S : ℕ → List O → Prop) : ∀ n h, Forecasts e η M A h → M.Alive h → A.Alive h →
    A.stretch β A.loss S n h - (x + slack β B e η) * A.stretch β (fun _ _ => 1) S n h ≤ M.stretch β M.loss S n h - x * M.stretch β (fun _ _ => 1) S n h
  | 0, h, _, _, _ => by simp [stretch]
  | n + 1, h, hf, hM, hA => by
    have hb : 0 < 1 - β := by linarith
    have hs : 0 ≤ slack β B e η := by unfold slack; positivity
    have hc := hf h List.suffix_rfl hM hA
    rcases hB.eq_or_lt with hB0 | hB0
    · -- nothing can be lost
      have a1 := loss_le_time (A := A) h0 h1 hB S (n + 1) h
      have a2 := time_nonneg (A := A) h0 S (n + 1) h
      have a3 := stretch_nonneg (A := M) (S := S) h0 hB M.loss_meas (fun k w => ⟨M.loss_nonneg k w, M.loss_le k w⟩) (n + 1) h
      obtain rfl : x = 0 := by linarith
      have a4 := mul_nonpos_of_nonpos_of_nonneg hB0.ge a2
      nlinarith [mul_nonneg hs a2]
    set lo := -(x / (1 - β)) with hlo
    set R := B / (1 - β) with hR
    have hR0 : 0 < R := by positivity
    have hlo0 : lo ≤ 0 ∧ 0 ≤ lo + R := ⟨neg_nonpos.2 (by positivity), by
      rw [hlo, hR, neg_add_eq_sub, ← sub_div]; exact div_nonneg (by linarith) hb.le⟩
    set WA : List O → ℝ := fun h' => if S n h' then A.stretch β A.loss S n h' - (x + slack β B e η) * A.stretch β (fun _ _ => 1) S n h' else 0
    set WM : List O → ℝ := fun h' => if S n h' then M.stretch β M.loss S n h' - x * M.stretch β (fun _ _ => 1) S n h' else 0
    have hWM : ∀ h', lo ≤ WM h' ∧ WM h' ≤ lo + R := fun h' => by
      simp only [WM]; split_ifs; · exact value_mem h0 h1 hB hx hxB S n h'
      · exact hlo0
    have hWA : ∀ h', WA h' ≤ lo + R := fun h' => by
      simp only [WA]; split_ifs
      · have a1 := (value_mem (A := A) h0 h1 hB hx hxB S n h').2
        nlinarith [mul_nonneg hs (time_nonneg (A := A) h0 S n h')]
      · exact hlo0.2
    have hWAb : ∃ C, ∀ h', |WA h'| ≤ C := by
      refine ⟨B / (1 - β) + (x + slack β B e η) * (1 / (1 - β)), fun h' => ?_⟩
      simp only [WA]; split_ifs
      · refine (abs_sub _ _).trans (add_le_add (stretch_abs h0 h1 hB A.loss_meas (fun k w => by rw [abs_of_nonneg (A.loss_nonneg k w)]; exact A.loss_le k w) n h') ?_)
        rw [abs_mul, abs_of_nonneg (by linarith : 0 ≤ x + slack β B e η)]
        exact mul_le_mul_of_nonneg_left (stretch_abs h0 h1 zero_le_one (fun _ => measurable_const) (fun _ _ => by simp) n h') (by linarith)
      · simp; positivity
    obtain ⟨C, hC⟩ := hWAb
    -- where the forecast holds the outcome impossible, only the range is known
    set W : O → ℝ := fun o => if M.Alive (o :: h) then WM (o :: h) else lo + R
    have hW : ∀ o, lo ≤ W o ∧ W o ≤ lo + R := fun o => by
      simp only [W]; split_ifs; · exact hWM _
      · exact ⟨by linarith, le_rfl⟩
    have habs : ∀ {u : ℝ}, lo ≤ u ∧ u ≤ lo + R → |u| ≤ |lo| + R := fun hu => by
      rw [abs_le]; constructor <;> linarith [hu.1, hu.2, neg_abs_le lo, le_abs_self lo]
    have b1 : A.avg h (fun w => WA (A.out h.length w :: h)) ≤ A.avg h fun w => W (A.out h.length w) :=
      avg_le_alive (nice_out (φ := fun o => WA (o :: h)) (fun o => hC _) _) (nice_out (fun o => habs (hW o)) _) fun w hw => by
        simp only [W]; split_ifs with h2
        · simp only [WA, WM]; split_ifs
          · exact stretch_forecast he hη hx hxB S n _ (hf.cons _) h2 hw
          · exact le_rfl
        · exact hWA _
    have b2 := hc.range hR0 hW hM hA
    have b3 : M.avg h (fun w => W (M.out h.length w)) ≤ M.avg h fun w => WM (M.out h.length w :: h) :=
      avg_le_alive (nice_out (fun o => habs (hW o)) _) (nice_out (φ := fun o => WM (o :: h)) (fun o => habs (hWM _)) _) fun w hw => by
        simp only [W]; rw [ite_eq_left hw]
    rw [stretch_sub h0 hB, stretch_sub h0 hB, next_split (φ := WA) hC hA, next_split (φ := WM) (fun h' => habs (hWM h')) hM]
    have b4 := mul_le_mul_of_nonneg_left (b1.trans (b2.trans (add_le_add b3 le_rfl))) h0
    have b5 := (abs_le.1 hc.mean).1
    rw [slack]; linarith

/-- The price is off by at most the slack. -/
theorem price_forecast_le (he : 0 ≤ e) (hη : 0 ≤ η) (hf : Forecasts e η M A h) (hM : M.Alive h) (hA : A.Alive h) :
    A.price β h ≤ M.price β h + slack β B e η := by
  have hb : 0 < 1 - β := by linarith
  have hs : 0 ≤ slack β B e η := by unfold slack; positivity
  have h2 := price_mem (A := A) h0 h1 hB h
  have h3 := price_mem (A := M) h0 h1 hB h
  by_contra h4
  push Not at h4
  obtain ⟨x, h5, h6⟩ := exists_between (show M.price β h < A.price β h - slack β B e η by linarith)
  have hx : 0 ≤ x := h3.1.trans h5.le
  obtain ⟨S, n, h7⟩ := price_tight h0 h1 hB h5 (by linarith)
  have h8 := stretch_forecast (e := e) (η := η) h0 h1 hB he hη hx (by linarith) S (n + 1) h hf hM hA
  have h9 := price_mul_le (A := A) h0 h1 hB S (n + 1) h
  have h10 := time_ge (A := A) h0 S n hA
  nlinarith

theorem price_forecast (he : 0 ≤ e) (hη : 0 ≤ η) (hf : Forecasts e η M A h) (hM : M.Alive h) (hA : A.Alive h) :
    |A.price β h - M.price β h| ≤ slack β B e η := by
  have h2 := price_forecast_le h0 h1 hB he hη hf hM hA
  have h3 := price_forecast_le h0 h1 hB he hη hf.symm hA hM
  rw [abs_le]; constructor <;> linarith
end
end Skill

/-! ### An agent that prices by its forecasts -/

section Agent
variable {I O : Type*} [Fintype I] [Nonempty I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E F : I → Type*} [∀ i, MeasurableSpace (E i)] [∀ i, MeasurableSpace (F i)]
  {B β e η ρ ε : ℝ} {A : ∀ i, Skill (E i) O B}

/-- What the agent believes when a stretch may start: for every skill a forecast that is right up to `e` and `η`. -/
def Informed (e η : ℝ) (M : ∀ i, Skill (F i) O B) (A : ∀ i, Skill (E i) O B) (H : List (I × O)) : Prop :=
  ∀ i, (M i).Alive (about i H) ∧ (A i).Alive (about i H) ∧ Skill.Forecasts e η (M i) (A i) (about i H)

/-- A stretch that is roughly best by the forecasts is roughly best, with `ε + (1 + ρ) slack` for `ε`. -/
theorem fresh_forecast (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (he : 0 ≤ e) (hη : 0 ≤ η) (hρ : 0 ≤ ρ) {M : ∀ i, Skill (F i) O B} {H : List (I × O)} (hi : Informed e η M A H)
    {p : Plan I O} {y : ℝ} (hy : y ≤ B) (hp : Fresh M β ρ ε p y H) : Fresh A β ρ (ε + (1 + ρ) * Skill.slack β B e η) p (y + Skill.slack β B e η) H := by
  have hb : 0 < 1 - β := by linarith
  have hs : 0 ≤ Skill.slack β B e η := by unfold Skill.slack; positivity
  obtain ⟨hM, hA, hf⟩ := hi p.skill
  refine ⟨add_nonneg hp.nonneg hs, (Skill.stretch_forecast h0 h1 hB he hη hp.nonneg hy p.go (p.left + 1) _ hf hM hA).trans hp.good, ?_⟩
  have h2 : minPrice M β H ≤ minPrice A β H + Skill.slack β B e η := by
    rw [← sub_le_iff_le_add]
    refine le_ciInf fun i => ?_
    obtain ⟨hM, hA, hf⟩ := hi i
    linarith [minPrice_le (A := M) (β := β) H i, Skill.price_forecast_le h0 h1 hB he hη hf.symm hA hM]
  linarith [hp.near, mul_le_mul_of_nonneg_left h2 hρ]

/-- An agent that prices with the forecasts `M H` it has when a stretch starts, and then keeps to the stretch until the stretch's own rule ends it. The forecasts may be fitted anew at
every start. -/
structure Follows (β ρ ε : ℝ) (M : List (I × O) → ∀ i, Skill (F i) O B) (pl : List (I × O) → Plan I O) (y : List (I × O) → ℝ) : Prop where
  start : Fresh (M []) β ρ ε (pl []) (y []) []
  step : ∀ H o, if (pl H).go (pl H).left (o :: about (pl H).skill H) ∧ (pl H).left ≠ 0 then
      pl (((pl H).skill, o) :: H) = ⟨(pl H).skill, (pl H).go, (pl H).left - 1⟩ ∧ y (((pl H).skill, o) :: H) = y H
    else Fresh (M (((pl H).skill, o) :: H)) β ρ ε (pl (((pl H).skill, o) :: H)) (y (((pl H).skill, o) :: H)) (((pl H).skill, o) :: H)

/-- Forecast errors become the `ε` of `Commits`, with no debt. -/
theorem commits_forecast (h0 : 0 ≤ β) (h1 : β < 1) (hB : 0 ≤ B) (he : 0 ≤ e) (hη : 0 ≤ η) (hρ : 0 ≤ ρ) {M : List (I × O) → ∀ i, Skill (F i) O B} (hi : ∀ H, Informed e η (M H) A H)
    {pl : List (I × O) → Plan I O} {y : List (I × O) → ℝ} (hy : ∀ H, y H ≤ B) (hf : Follows β ρ ε M pl y) :
    Commits A β ρ (ε + (1 + ρ) * Skill.slack β B e η) 0 pl fun H => y H + Skill.slack β B e η := by
  refine ⟨fresh_forecast h0 h1 hB he hη hρ (hi _) (hy _) hf.start, fun H o => ?_⟩
  have h2 := hf.step H o
  split_ifs at h2 with h3
  · exact .inl ⟨h3.1, h3.2, h2.1, by rw [h2.2]⟩
  · refine .inr ⟨fresh_forecast h0 h1 hB he hη hρ (hi _) (hy _) h2, ?_⟩
    rw [owed]; split_ifs with h4
    · have h5 : (pl H).left = 0 := by by_contra h6; exact h3 ⟨h4, h6⟩
      rw [h5]; simp [Skill.stretch]
    · simp

/-- `N` episodes. An error `e` in the mean loss of the next practice costs about `2 e` per episode, an error `η` in the law of what it shows about `2 η N B`. -/
theorem forecast_const (hB : 0 ≤ B) (he : 0 ≤ e) (hη : 0 ≤ η) (hε : 0 ≤ ε) {N : ℕ} (hN : 0 < N) {c D : ℝ} (hc : 0 ≤ c) (hA : Harm A c D) {M : List (I × O) → ∀ i, Skill (F i) O B}
    (hi : ∀ H, Informed e η (M H) A H) {pl : List (I × O) → Plan I O} {y : List (I × O) → ℝ} (hy : ∀ H, y H ≤ B) (hf : Follows (N / (N + 1)) 1 ε M pl y) (σ : List (I × O) → I) :
    shortfall A (fun H => (pl H).skill) N ≤ ((1 + 1 / (N : ℝ)) ^ (N - 1) + c) * shortfall A σ N + D + (1 + 1 / (N : ℝ)) ^ (N - 1) * (N + 1) * (ε + 2 * (e + η * N * B)) := by
  obtain ⟨h0, h1, hb⟩ := life_discount hN
  have hs : Skill.slack ((N : ℝ) / (N + 1)) B e η = e + η * N * B := by
    rw [Skill.slack, div_eq_mul_one_div B, hb]; have : (N : ℝ) + 1 ≠ 0 := by positivity
    field_simp
  have h2 := rough_const hB hc hA hN le_rfl (add_nonneg hε (mul_nonneg (by norm_num) (by rw [hs]; positivity))) le_rfl (commits_forecast h0 h1 hB he hη zero_le_one hi hy hf) σ
  rw [hs] at h2
  refine h2.trans (le_of_eq (by ring))
end Agent

/-! ### A break-through that the forecast leaves out -/

section Hazard
variable {p : Set.Ioo (0 : ℝ) 1} {β : ℝ} {h : List Bool}

/-- The law of the number of tries before the first success, with chance `p` per try. -/
noncomputable def firstAt (p : Set.Ioo (0 : ℝ) 1) : Measure ℕ := Measure.sum fun n => ENNReal.ofReal ((1 - p) ^ n * p) • Measure.dirac n

lemma firstAt_pos (p : Set.Ioo (0 : ℝ) 1) : 0 < (p : ℝ) ∧ 0 < 1 - (p : ℝ) := ⟨p.2.1, sub_pos.2 p.2.2⟩

instance : IsProbabilityMeasure (firstAt p) := ⟨by
  obtain ⟨h1, h2⟩ := firstAt_pos p
  have h3 : HasSum (fun n : ℕ => (1 - (p : ℝ)) ^ n * p) 1 := by
    have := (hasSum_geometric_of_lt_one h2.le (by linarith)).mul_right (p : ℝ)
    rwa [sub_sub_cancel, inv_mul_cancel₀ h1.ne'] at this
  rw [firstAt, Measure.sum_apply _ MeasurableSet.univ]
  simp only [smul_apply, measure_univ, smul_eq_mul, mul_one]
  rw [← ENNReal.ofReal_tsum_of_nonneg (fun n => by positivity) h3.summable, h3.tsum_eq, ENNReal.ofReal_one]⟩

lemma firstAt_singleton (n : ℕ) : (firstAt p).real {n} = (1 - p) ^ n * p := by
  obtain ⟨h1, h2⟩ := firstAt_pos p
  rw [measureReal_def, firstAt, Measure.sum_apply _ (measurableSet_singleton n), tsum_eq_single n fun m hm => by simp [hm]]
  simp only [smul_apply, smul_eq_mul, Measure.dirac_apply_of_mem (Set.mem_singleton n), mul_one]
  exact ENNReal.toReal_ofReal (by positivity)

/-- Every practice loses 1 until the break-through and nothing after it. Each practice brings it with chance `p`, and shows whether it has come. -/
noncomputable def breaks (p : Set.Ioo (0 : ℝ) 1) : Skill ℕ Bool 1 where
  law := firstAt p
  prob := inferInstance
  out k T := decide (T ≤ k)
  loss k T := if T < k then 0 else 1
  out_meas _ := measurable_from_top
  loss_meas _ := measurable_from_top
  loss_nonneg k T := by split_ifs <;> norm_num
  loss_le k T := by split_ifs <;> norm_num

/-- The forecast that it never comes. -/
noncomputable def never : Skill Unit Bool 1 where
  law := Measure.dirac ()
  prob := inferInstance
  out _ _ := false
  loss _ _ := 1
  out_meas _ := measurable_const
  loss_meas _ := measurable_const
  loss_nonneg _ _ := zero_le_one
  loss_le _ _ := le_rfl

lemma never_alive (hh : never.Alive h) : ∀ o ∈ h, o = false := by
  intro o ho
  by_contra h2
  refine hh ?_
  have h3 : never.at_ h = ∅ := by
    induction h with
    | nil => cases ho
    | cons a h ih =>
      rcases List.mem_cons.1 ho with rfl | ho
      · ext w; simp [Skill.at_, never, Ne.symm h2]
      · rw [Skill.at_]
        by_cases h4 : never.Alive h
        · rw [ih h4 ho, Set.empty_inter]
        · rw [Skill.Alive, not_not, measureReal_eq_zero_iff] at h4
          have : never.at_ h = ∅ := by
            by_contra h5
            obtain ⟨w, hw⟩ := Set.ne_empty_iff_nonempty.1 h5
            have h6 : never.at_ h = Set.univ := Set.eq_univ_of_forall fun v => by cases v; cases w; exact hw
            rw [h6] at h4; simp [never] at h4
          rw [this, Set.empty_inter]
  rw [h3]; simp

lemma never_at (hh : ∀ o ∈ h, o = false) : never.at_ h = Set.univ := by
  induction h with
  | nil => rfl
  | cons a h ih =>
    rw [Skill.at_, ih fun o ho => hh o (List.mem_cons_of_mem _ ho), hh a List.mem_cons_self]
    ext w; simp [never]

lemma never_avg (hh : ∀ o ∈ h, o = false) (f : Unit → ℝ) : never.avg h f = f () := by
  rw [Skill.avg, never_at hh]; simp [never]

lemma breaks_at (hh : ∀ o ∈ h, o = false) : (breaks p).at_ h = {T | h.length ≤ T} := by
  induction h with
  | nil => ext; simp [Skill.at_]
  | cons a h ih =>
    rw [Skill.at_, ih fun o ho => hh o (List.mem_cons_of_mem _ ho), hh a List.mem_cons_self]
    ext T; simp only [breaks, Set.mem_inter_iff, Set.mem_ofPred_eq, decide_eq_false_iff_not, List.length_cons]; omega

lemma breaks_late (n : ℕ) : (firstAt p).real {T | n ≤ T} = (1 - (p : ℝ)) ^ n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h2 : {T : ℕ | n ≤ T} = {n} ∪ {T | n + 1 ≤ T} := by ext T; simp only [Set.mem_ofPred_eq, Set.mem_union, Set.mem_singleton_iff]; omega
    have h3 := measureReal_union (μ := firstAt p) (s₁ := {n}) (s₂ := {T : ℕ | n + 1 ≤ T}) (Set.disjoint_left.2 fun T h4 h5 => by
      simp only [Set.mem_singleton_iff, Set.mem_ofPred_eq] at h4 h5; omega) MeasurableSet.of_discrete
    rw [← h2, ih, firstAt_singleton] at h3
    rw [pow_succ]; linarith

/-- The chance that the first practices show nothing, as the forecast `never` has it for sure. -/
theorem breaks_unseen (n : ℕ) : 1 - n * (p : ℝ) ≤ (breaks p).law.real ((breaks p).at_ (List.replicate n false)) := by
  rw [breaks_at fun o ho => List.eq_of_mem_replicate ho, List.length_replicate]
  change _ ≤ (firstAt p).real _
  rw [breaks_late n]
  have := one_add_mul_le_pow (a := -(p : ℝ)) (by linarith [p.2.2]) n
  rw [sub_eq_add_neg 1 (p : ℝ)]; linarith

lemma breaks_avg (hh : ∀ o ∈ h, o = false) {f : ℕ → ℝ} {a b : ℝ} (hf : Nice f) (ha : f h.length = a) (hb : ∀ T, h.length < T → f T = b) :
    (breaks p).avg h f = p * a + (1 - p) * b := by
  have hq := (firstAt_pos p).2
  have h2 : {T : ℕ | h.length ≤ T} = {h.length} ∪ {T | h.length + 1 ≤ T} := by ext T; simp only [Set.mem_ofPred_eq, Set.mem_union, Set.mem_singleton_iff]; omega
  rw [Skill.avg, breaks_at hh]
  change ((firstAt p).real _)⁻¹ * ∫ T in {T | h.length ≤ T}, f T ∂firstAt p = _
  rw [breaks_late _, h2, setIntegral_union (Set.disjoint_left.2 fun T h4 h5 => by simp only [Set.mem_singleton_iff, Set.mem_ofPred_eq] at h4 h5; omega)
    MeasurableSet.of_discrete hf.int.integrableOn hf.int.integrableOn,
    setIntegral_congr_fun (g := fun _ => a) MeasurableSet.of_discrete (fun T hT => by rw [Set.mem_singleton_iff.1 hT, ha]),
    setIntegral_congr_fun (g := fun _ => b) MeasurableSet.of_discrete (fun T hT => hb T hT),
    setIntegral_const, setIntegral_const, breaks_late _, firstAt_singleton, smul_eq_mul, smul_eq_mul, pow_succ]
  field_simp

lemma breaks_alive (hh : ∀ o ∈ h, o = false) : (breaks p).Alive h := by
  have hq := (firstAt_pos p).2
  rw [Skill.Alive, breaks_at hh]; change (firstAt p).real _ ≠ 0
  rw [breaks_late _]; positivity

/-- The forecast has every mean loss right and misses a chance `p` in what each practice shows. -/
theorem never_forecasts (h : List Bool) : Skill.Forecasts 0 p never (breaks p) h := by
  intro h' _ hM _
  have hh := never_alive hM
  constructor
  · rw [never_avg hh, breaks_avg (a := 1) (b := 1) hh (Skill.nice_loss _) (by simp [breaks]) fun T hT => by simp [breaks, hT.le]]
    simp [never]
  · intro φ hφ
    rw [never_avg hh, breaks_avg (a := φ true) (b := φ false) hh (Skill.nice_out (C := 1) (fun o => abs_le.2 ⟨by linarith [(hφ o).1], (hφ o).2⟩) _)
      (by simp [breaks]) fun T hT => by simp [breaks, not_le.2 hT]]
    have h2 : φ (never.out h'.length ()) = φ false := rfl
    rw [h2, show φ false - (p * φ true + (1 - p) * φ false) = p * (φ false - φ true) by ring, abs_mul, abs_of_nonneg p.2.1.le]
    refine mul_le_of_le_one_right p.2.1.le (abs_le.2 ⟨?_, ?_⟩) <;> linarith [(hφ true).1, (hφ true).2, (hφ false).1, (hφ false).2]

lemma never_price (h0 : 0 ≤ β) (h1 : β < 1) : never.price β h = 1 := by
  refine le_antisymm (Skill.price_mem h0 h1 zero_le_one h).2 (not_lt.1 fun h2 => ?_)
  obtain ⟨S, n, h3⟩ := Skill.price_tight h0 h1 zero_le_one h2 le_rfl
  have h4 : (never.loss : ℕ → Unit → ℝ) = fun _ _ => 1 := rfl
  rw [h4, one_mul] at h3; exact lt_irrefl _ h3

/-- After the break-through nothing is lost. -/
lemma breaks_free (ht : true ∈ h) (n : ℕ) : (breaks p).stretch β (breaks p).loss (fun _ _ => True) n h = 0 := by
  have key : ∀ {h : List Bool}, true ∈ h → ∀ T ∈ (breaks p).at_ h, T < h.length := by
    intro h
    induction h with
    | nil => intro h; cases h
    | cons a h ih =>
      intro h2 T hT
      rcases List.mem_cons.1 h2 with rfl | h2
      · have := hT.2; simp only [breaks, Set.mem_ofPred_eq, decide_eq_true_eq] at this; exact Nat.lt_succ_of_le this
      · exact (ih h2 T hT.1).trans (Nat.lt_succ_self _)
  induction n generalizing h with
  | zero => rfl
  | succ n ih =>
    rw [Skill.stretch, Skill.avg, setIntegral_congr_fun (g := fun _ => 0) (Skill.at_meas h) (fun T hT => by
      have h2 : (breaks p).loss h.length T = 0 := by simp [breaks, key ht T hT]
      simp only [h2, ih (List.mem_cons_of_mem _ ht), ite_self, mul_zero, add_zero])]
    simp

/-- The forecast says 1. The true price is far below as soon as `p` is not small against `1 - β`, that is against 1 / (length of the life). -/
theorem breaks_price (h0 : 0 ≤ β) (h1 : β < 1) (hh : ∀ o ∈ h, o = false) : (breaks p).price β h ≤ (1 - β) / (1 - β + β * p) := by
  have hb : 0 < 1 - β := by linarith
  have hp0 : 0 ≤ (p : ℝ) := p.2.1.le
  have hd : 0 < 1 - β + β * p := by positivity
  have ht : ∀ n (h : List Bool), (∀ o ∈ h, o = false) → (breaks p).stretch β (breaks p).loss (fun _ _ => True) n h ≤ 1 / (1 - β + β * p) := by
    intro n
    induction n with
    | zero => intro h _; simp only [Skill.stretch]; positivity
    | succ n ih =>
      intro h hh
      have h2 := Skill.stretch_nice (A := breaks p) (S := fun _ _ => True) h0 zero_le_one (breaks p).loss_meas (fun k T => by
        rw [abs_of_nonneg ((breaks p).loss_nonneg k T)]; exact (breaks p).loss_le k T) n h
      rw [Skill.stretch, breaks_avg (a := 1) (b := 1 + β * (breaks p).stretch β (breaks p).loss (fun _ _ => True) n (false :: h)) hh h2
        (by simp [breaks]; right; exact breaks_free List.mem_cons_self n) fun T hT => by
          have h3 : (breaks p).out h.length T = false := by simp [breaks, hT]
          have h4 : (breaks p).loss h.length T = 1 := by simp [breaks, hT.le]
          rw [h3, h4]; simp]
      have h3 := ih (false :: h) (by simpa using hh)
      have h4 := mul_le_mul_of_nonneg_left h3 (mul_nonneg (sub_nonneg.2 p.2.2.le) h0)
      have h5 : 1 + (1 - (p : ℝ)) * β * (1 / (1 - β + β * p)) = 1 / (1 - β + β * p) := by field_simp; ring
      linarith
  have hT : ∀ n (h : List Bool), (∀ o ∈ h, o = false) → (breaks p).stretch β (fun _ _ => 1) (fun _ _ => True) n h = (1 - β ^ n) / (1 - β) := by
    have hall : ∀ n (h : List Bool), (breaks p).Alive h → (breaks p).stretch β (fun _ _ => 1) (fun _ _ => True) n h = (1 - β ^ n) / (1 - β) := by
      intro n
      induction n with
      | zero => intro h _; simp [Skill.stretch]
      | succ n ih =>
        intro h ha
        have h2 := Skill.stretch_nice (A := breaks p) (S := fun _ _ => True) (f := fun _ _ => 1) h0 zero_le_one (fun _ => measurable_const) (fun _ _ => by simp) n h
        have h3 : (1 : ℝ) + β * ((1 - β ^ n) / (1 - β)) = (1 - β ^ (n + 1)) / (1 - β) := by field_simp; ring
        rw [Skill.stretch, ← h3, ← Skill.avg_one (A := breaks p) ha (1 + β * ((1 - β ^ n) / (1 - β)))]
        exact le_antisymm (Skill.avg_le_alive h2 (Nice.const _) fun w hw => by simp [ih _ hw]) (Skill.avg_le_alive (Nice.const _) h2 fun w hw => by simp [ih _ hw])
    exact fun n h hh => hall n h (breaks_alive hh)
  have h2 : ∀ n, (breaks p).price β h * ((1 - β ^ n) / (1 - β)) ≤ 1 / (1 - β + β * p) := fun n => by
    rw [← hT n h hh]; exact (Skill.price_mul_le h0 h1 zero_le_one _ n h).trans (ht n h hh)
  have h3 := le_of_tendsto' ((((tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).const_sub 1).div_const (1 - β)).const_mul ((breaks p).price β h)) h2
  rw [sub_zero, mul_one_div, div_le_iff₀ hb] at h3
  exact h3.trans (le_of_eq (by ring))

/-- A life of `N` episodes, a break-through with chance `1 / N` per practice, a forecast without it. Every mean loss is right and each step is off by `1 / N`. The forecast says 1, the
price is at most `1 / 2`, and with chance at least `1 - n / N` the first `n` practices show nothing that speaks against the forecast. -/
theorem half_price {N : ℕ} (hN : 1 < N) : ∃ A : Skill ℕ Bool 1, Skill.Forecasts 0 (1 / N) never A [] ∧ never.price (N / (N + 1)) [] = 1 ∧ A.price (N / (N + 1)) [] ≤ 1 / 2 ∧
    ∀ n : ℕ, 1 - n / (N : ℝ) ≤ A.law.real (A.at_ (List.replicate n false)) ∧ never.law.real (never.at_ (List.replicate n false)) = 1 := by
  have hN0 : (1 : ℝ) < N := by exact_mod_cast hN
  have hp : (0 : ℝ) < 1 / N ∧ (1 : ℝ) / N < 1 := ⟨by positivity, by rw [div_lt_one (by positivity)]; exact hN0⟩
  let p : Set.Ioo (0 : ℝ) 1 := ⟨1 / N, hp⟩
  obtain ⟨h0, h1, -⟩ := life_discount (N := N) (by omega)
  refine ⟨breaks p, never_forecasts [], never_price h0 h1, (breaks_price h0 h1 (by simp)).trans (le_of_eq ?_), fun n => ⟨?_, ?_⟩⟩
  · change (1 - (N : ℝ) / (N + 1)) / (1 - N / (N + 1) + N / (N + 1) * (1 / N)) = _
    have : (N : ℝ) ≠ 0 := by positivity
    field_simp; ring
  · refine le_trans (le_of_eq ?_) (breaks_unseen n); change _ = 1 - n * ((1 : ℝ) / N); ring
  · rw [never_at fun o ho => List.eq_of_mem_replicate ho]; simp [never]
end Hazard
end Practice
end Bamdp

#print axioms Bamdp.Practice.forecast_const
#print axioms Bamdp.Practice.half_price
#print axioms Bamdp.Practice.Skill.price_forecast
