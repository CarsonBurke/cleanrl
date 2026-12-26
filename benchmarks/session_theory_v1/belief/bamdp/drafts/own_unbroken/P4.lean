import P3

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnUnbroken
open Gaussian PricedEpisodes OneLine

section Unique
variable {k H X U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [Fintype O] {Y : ℝ}
variable {B : Land k X U O} {M : Mind k H Y} {x₀ : X} {P : H → ℝ≥0∞} [Finite U] [Nonempty U]

/-- In `n` acts the best loses no more than `n` times what it does in one, and the price of a place each time. -/
lemma best_small (hY : 0 < Y) (hP : Fair M P) (hB : Back B M x₀ P) (n : ℕ) (h) : best B M n x₀ h ≤ n * (best B M 1 x₀ h + P h) := by
  induction n generalizing h with
  | zero => exact zero_le
  | succ n ih =>
    have h1 : ∀ x h, best B M n x h ≤ n * (best B M 1 x₀ h + P h) + P h := fun x h => (hB n x h).trans (add_le_add (ih h) le_rfl)
    have f1 : Fair M fun h => n * (best B M 1 x₀ h + P h) + P h := (((best_fair hY best_meas 1 x₀).add hP).mul (ENNReal.natCast_ne_top n)).add hP
    have e1 : best B M 1 x₀ h = ⨅ u, miss B M x₀ h u := iInf_congr fun u => by
      have : step B M (best B M 0) x₀ h u = 0 := le_antisymm (step_fair (fair_const hY 0) x₀ h u) zero_le
      rw [this, add_zero]
    calc _ ≤ ⨅ u, miss B M x₀ h u + (n * (best B M 1 x₀ h + P h) + P h) := iInf_mono fun u => add_le_add le_rfl ((step_mono h1 x₀ h u).trans (step_fair f1 x₀ h u))
      _ = _ := by rw [← ENNReal.iInf_add, ← e1]; push_cast; ring

/-- **The equation has one solution** that grows no faster than the acts done: `own`. -/
theorem own_unique (hY : 0 < Y) (hP : Fair M P) (hB : Back B M x₀ P) (fin : ∀ h, best B M 1 x₀ h ≠ ⊤ ∧ P h ≠ ⊤) :
    Own B M (own B M) ∧ (∃ C : H → ℝ≥0∞, Fair M C ∧ (∀ h, C h ≠ ⊤) ∧ ∀ t x h, own B M t x h ≤ (t + 1 : ℕ) * C h) ∧
    ∀ W : ℕ → X → H → ℝ≥0∞, Own B M W → ∀ C : H → ℝ≥0∞, Fair M C → (∀ h, C h ≠ ⊤) → (∀ t x h, W t x h ≤ (t + 1 : ℕ) * C h) → W = own B M := by
  let _ : MeasurableSpace U := ⊤
  have _ : MeasurableSingletonClass U := ⟨fun _ => trivial⟩
  refine ⟨own_is.1, ⟨fun h => 2 * (best B M 1 x₀ h + P h) + 2 * P h, (((best_fair hY best_meas 1 x₀).add hP).mul (by simp)).add (hP.mul (by simp)), fun h => ?_, fun t x h => ?_⟩, fun W hO C hC fC hW => own_one hO hC fC hW⟩
  · obtain ⟨h1, h2⟩ := fin h; finiteness
  · have t1 : (1 : ℝ≥0∞) ≤ (t + 1 : ℕ) := by exact_mod_cast Nat.succ_le_succ t.zero_le
    calc _ ≤ 2 * (best B M (t + 1) x₀ h + P h) := own_le hY hP hB t x h
      _ ≤ 2 * ((t + 1 : ℕ) * (best B M 1 x₀ h + P h) + (t + 1 : ℕ) * P h) := by gcongr; exacts [best_small hY hP hB _ h, le_mul_of_one_le_left' t1]
      _ = _ := by ring
end Unique

/-! ### In a given world -/

section World
variable {k H X U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [Fintype O] {Y : ℝ}
variable (B : Land k X U O) (M : Mind k H Y)

/-- What an agent pays in `n` acts **in the world `w`**, by the price `φ w x u`. The agent has the place, the record and its age, and nothing of `w`. -/
noncomputable def paid (φ : (k → ℝ) → X → U → ℝ≥0∞) (act : ℕ → X → H → U) : ℕ → ℕ → X → (k → ℝ) → H → ℝ≥0∞
  | 0, _, _, _, _ => 0
  | n + 1, t, x, w, h => φ w x (act t x h) + ∑ o, ENNReal.ofReal (B.p x (act t x h) o) * asks M (B.key x (act t x h) o) (paid φ act n (t + 1) (B.move x (act t x h) o)) w h

variable {B M} {act : ℕ → X → H → U} {φ ψ : (k → ℝ) → X → U → ℝ≥0∞}

lemma paid_meas [Countable U] [MeasurableSpace U] [MeasurableSingletonClass U] (ha : ∀ t x, Measurable (act t x)) (hφ : ∀ x u, Measurable fun w => φ w x u) (n) : ∀ t x, Measurable fun q : (k → ℝ) × H => paid B M φ act n t x q.1 q.2 := by
  induction n with
  | zero => exact fun _ _ => measurable_const
  | succ n ih =>
    exact fun t x => act_meas (G := fun u q => φ q.1 x u + ∑ o, ENNReal.ofReal (B.p x u o) * asks M (B.key x u o) (paid B M φ act n (t + 1) (B.move x u o)) q.1 q.2) ((ha t x).comp measurable_snd)
      fun u => ((hφ x u).comp measurable_fst).add (Finset.measurable_sum _ fun o _ => (asks_meas M (F := paid B M φ act n (t + 1) (B.move x u o)) _ (ih _ _)).const_mul _)

/-- **In the mean over the worlds**, by what is believed at the start, that is the sum the agent reckons with. -/
theorem paid_mean [Countable U] [MeasurableSpace U] [MeasurableSingletonClass U] (hY : 0 < Y) (ha : ∀ t x, Measurable (act t x)) (hφ : ∀ x u, Measurable fun w => φ w x u) (n) : ∀ t x h,
    ∫⁻ w, M.bel h w * paid B M φ act n t x w h = tally B M act (fun t x h => mean M (fun w _ => φ w x (act t x h)) h) n t x h := by
  induction n with
  | zero => intro t x h; simp [paid, tally]
  | succ n ih =>
    intro t x h
    set u := act t x h with hu
    have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
    have ma : ∀ o, Measurable fun w => M.bel h w * asks M (B.key x u o) (paid B M φ act n (t + 1) (B.move x u o)) w h := fun o => by
      have h1 : Measurable fun q : (k → ℝ) × H => asks M (B.key x u o) (paid B M φ act n (t + 1) (B.move x u o)) q.1 q.2 := asks_meas M (F := paid B M φ act n (t + 1) (B.move x u o)) _ (paid_meas ha hφ n _ _)
      exact (M.bel_meas h).mul (h1.comp mh)
    have e1 : ∀ w, M.bel h w * paid B M φ act (n + 1) t x w h = M.bel h w * φ w x u + ∑ o, ENNReal.ofReal (B.p x u o) * (M.bel h w * asks M (B.key x u o) (paid B M φ act n (t + 1) (B.move x u o)) w h) := fun w => by
      rw [paid, mul_add, mul_sum]; exact congrArg _ (Finset.sum_congr rfl fun o _ => mul_left_comm _ _ _)
    simp only [e1]
    rw [lintegral_add_left ((M.bel_meas h).mul (hφ x u)), lintegral_finsetSum _ fun o _ => (ma o).const_mul _, tally, step]
    refine congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun o _ => ?_)
    rw [lintegral_const_mul _ (ma o)]
    refine congrArg _ ?_
    have h2 := told_mean M hY (paid_meas (B := B) (M := M) ha hφ n (t + 1) (B.move x u o)) (B.key x u o) h
    rw [show mean M (paid B M φ act n (t + 1) (B.move x u o)) = tally B M act (fun t x h => mean M (fun w _ => φ w x (act t x h)) h) n (t + 1) (B.move x u o) from funext (ih _ _)] at h2
    exact h2.symm

lemma lost_is [Countable U] [MeasurableSpace U] [MeasurableSingletonClass U] (hY : 0 < Y) (ha : ∀ t x, Measurable (act t x)) (n t x h) : ∫⁻ w, M.bel h w * paid B M B.lack act n t x w h = lost B M act n t x h := paid_mean hY ha B.mlack n t x h
end World

/-! ### Every place can be come to: what a place is worth -/

section Trips
variable {k H X U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [Fintype O] {Y : ℝ}

/-- From `x` one act can lead to `x'`, with some chance. -/
def Leads (p : X → U → O → ℝ) (move : X → U → O → X) (x x' : X) : Prop := ∃ u o, 0 < p x u o ∧ move x u o = x'

/-- From `x` there are `n` acts that can lead to `y`. -/
def Within (p : X → U → O → ℝ) (move : X → U → O → X) (y : X) : ℕ → X → Prop
  | 0, x => x = y
  | n + 1, x => ∃ x', Leads p move x x' ∧ Within p move y n x'

/-- **The way back**: in a finite body where `y` can be come to from every place, one rule comes to it from everywhere in a bounded number of acts in the mean. `D x` is a bound on it from `x`. -/
theorem trips [Finite X] [Nonempty U] {p : X → U → O → ℝ} {move : X → U → O → X} (nn : ∀ x u o, 0 ≤ p x u o) (one : ∀ x u, ∑ o, p x u o = 1) (y : X) (hr : ∀ x, Relation.ReflTransGen (Leads p move) x y) :
    ∃ (D : X → ℝ) (b : X → U) (C : ℝ), (∀ x, 0 ≤ D x ∧ D x ≤ C) ∧ ∀ x, x ≠ y → 1 + ∑ o, p x (b x) o * D (move x (b x) o) ≤ D x := by
  classical
  have : Nonempty X := ⟨y⟩
  have ex : ∀ x, ∃ n, Within p move y n x := fun x => by
    induction hr x using Relation.ReflTransGen.head_induction_on with
    | refl => exact ⟨0, rfl⟩
    | head h _ ih => obtain ⟨n, hn⟩ := ih; exact ⟨n + 1, _, h, hn⟩
  let d : X → ℕ := fun x => Nat.find (ex x)
  have dn : ∀ x, x ≠ y → ∃ u o, 0 < p x u o ∧ d (move x u o) + 1 ≤ d x := fun x hx => by
    have h0 : Within p move y (d x) x := Nat.find_spec (ex x)
    rcases hd : d x with _ | n
    · rw [hd] at h0; exact absurd h0 hx
    · rw [hd] at h0
      obtain ⟨x', ⟨u, o, h1, rfl⟩, h2⟩ := h0
      exact ⟨u, o, h1, Nat.succ_le_succ (Nat.find_min' (ex _) h2)⟩
  have dn' : ∀ x, ∃ (u : U) (o : O), x ≠ y → 0 < p x u o ∧ d (move x u o) + 1 ≤ d x := fun x => by
    by_cases hx : x = y
    · obtain ⟨o⟩ : Nonempty O := by
        by_contra hO; rw [not_nonempty_iff] at hO
        simpa using one x (Classical.arbitrary U)
      exact ⟨Classical.arbitrary U, o, fun h => absurd hx h⟩
    · obtain ⟨u, o, h⟩ := dn x hx; exact ⟨u, o, fun _ => h⟩
  choose b o hb using dn'
  obtain ⟨x₁, h₁⟩ := Finite.exists_min fun x => if x = y then (1 : ℝ) else p x (b x) (o x)
  set q : ℝ := if x₁ = y then (1 : ℝ) else p x₁ (b x₁) (o x₁) with hq
  have q0 : 0 < q := by
    rw [hq]; split_ifs with h
    · exact one_pos
    · exact (hb x₁ h).1
  have q1 : q ≤ 1 := by simpa using h₁ y
  have hq2 : ∀ x, x ≠ y → q ≤ p x (b x) (o x) := fun x hx => by simpa [hx] using h₁ x
  obtain ⟨x₂, h₂⟩ := Finite.exists_max d
  set η := q / 2 with hη
  have η0 : 0 < η := by positivity
  have η1 : η ≤ 1 := by linarith
  have c0 : 0 < (η ^ d x₂)⁻¹ := by positivity
  refine ⟨fun x => (η ^ d x₂)⁻¹ * (1 - η ^ d x), b, (η ^ d x₂)⁻¹, fun x => ⟨mul_nonneg c0.le (sub_nonneg.2 (pow_le_one₀ η0.le η1)), mul_le_of_le_one_right c0.le (sub_le_self _ (by positivity))⟩, fun x hx => ?_⟩
  obtain ⟨-, hd⟩ := hb x hx
  obtain ⟨n, hn⟩ : ∃ n, d x = n + 1 := ⟨d x - 1, by omega⟩
  have e1 : ∑ i, p x (b x) i * ((η ^ d x₂)⁻¹ * (1 - η ^ d (move x (b x) i))) = (η ^ d x₂)⁻¹ * (1 - ∑ i, p x (b x) i * η ^ d (move x (b x) i)) := by
    rw [mul_sub, mul_one, mul_sum, eq_sub_iff_add_eq, ← sum_add_distrib]
    calc _ = ∑ i, (η ^ d x₂)⁻¹ * p x (b x) i := Finset.sum_congr rfl fun i _ => by ring
      _ = _ := by rw [← mul_sum, one, mul_one]
  have e2 : q * η ^ n ≤ ∑ i, p x (b x) i * η ^ d (move x (b x) i) := by
    refine le_trans ?_ (single_le_sum (f := fun i => p x (b x) i * η ^ d (move x (b x) i)) (fun i _ => mul_nonneg (nn _ _ _) (by positivity)) (mem_univ (o x)))
    exact mul_le_mul (hq2 x hx) (pow_le_pow_of_le_one η0.le η1 (by omega)) (by positivity) (nn _ _ _)
  have e3 : η ^ d x₂ ≤ η ^ d x := pow_le_pow_of_le_one η0.le η1 (h₂ x)
  have e4 : q * η ^ n = 2 * η ^ d x := by rw [hn, pow_succ, hη]; ring
  dsimp only
  rw [e1]
  have : 1 ≤ (η ^ d x₂)⁻¹ * η ^ d x := by rw [inv_mul_eq_div, one_le_div (by positivity)]; exact e3
  nlinarith [mul_le_mul_of_nonneg_left (e4 ▸ e2) c0.le]

variable {B : Land k X U O} {M : Mind k H Y}

/-- **A way back is enough**: `D x h` pays for all that is lost by some rule on its way from `x` to `x₀`. How long that takes needn't be known. -/
theorem back_of {x₀ : X} {P : H → ℝ≥0∞} {D : X → H → ℝ≥0∞} (hD : ∀ x, Measurable (D x)) (hP : ∀ x h, D x h ≤ P h) (b : X → H → U)
    (hb : ∀ x h, x ≠ x₀ → miss B M x h (b x h) + step B M D x h (b x h) ≤ D x h) (hF : ∀ n, Fair M (best B M n x₀)) : Back B M x₀ P := by
  have key : ∀ n x h, best B M n x h ≤ D x h + best B M n x₀ h := fun n => by
    induction n with
    | zero => exact fun _ _ => zero_le
    | succ n ih =>
      intro x h
      by_cases hx : x = x₀
      · subst hx; exact le_add_self
      calc _ ≤ miss B M x h (b x h) + step B M (fun x h => D x h + best B M n x₀ h) x h (b x h) := (iInf_le _ (b x h)).trans (add_le_add le_rfl (step_mono ih x h _))
        _ ≤ miss B M x h (b x h) + (step B M D x h (b x h) + best B M n x₀ h) := by rw [step_add hD]; exact add_le_add le_rfl (add_le_add le_rfl (step_fair (hF n) x h _))
        _ ≤ D x h + best B M n x₀ h := by rw [← add_assoc]; exact add_le_add (hb x h hx) le_rfl
        _ ≤ _ := add_le_add le_rfl (best_up n x₀ h)
  exact fun n x h => (key n x h).trans ((add_comm _ _).le.trans (add_le_add le_rfl (hP x h)))
end Trips
end OwnUnbroken
end Bamdp
