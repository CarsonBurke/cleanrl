import BamdpGrowth

/-!
# Checks of `BamdpGrowth`, `BamdpClimb`, `BamdpScales`

* `mirror`, `half_not_two`: if what is found goes on growing, the first half of `Growth.half` stays true and the second does not.
* `one_by_one`: one rule, no number of tries set: for every `k` at once it does by then as well as `tries` with `m = k`. It has to know `g`.
* `harm`, `help_breaks`, `worse_breaks`: `one_way` stays true if practice of one way harms others; not if it helps others, nor if a way gets worse by its own practice.
* `look_cap`: no look of that kind makes finds more than `1 / (θ + q (1 - θ))` times cheaper. `Growth.look` does not say so.
* `weigh`: a second, wrong source, weighed right, always lowers the bound on the error.
* `falls`: a `Ladder` with any number of steps and with falls exists.
-/

open MeasureTheory ProbabilityTheory
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace GrowthChecks
open Growth

/-- `U x` is what is earned in the share `x` of the life after breadth. Pay that never falls with practice makes `U x / x` grow. -/
theorem mirror {F U : ℝ → ℝ} (F0 : ∀ x ∈ Set.Icc (0:ℝ) 1, 0 ≤ F x) (less : ∀ s t, 0 < s → s ≤ t → t ≤ 1 → s * F t ≤ t * F s)
    (U0 : ∀ x ∈ Set.Icc (0:ℝ) 1, 0 ≤ U x) (grows : ∀ s t, 0 < s → s ≤ t → t ≤ 1 → t * U s ≤ s * U t) {s : ℝ} (hs : 1 / 2 ≤ s) (hs1 : s < 1) :
    U (1 - s) * F s ≤ U s * F (1 - s) := by
  have h1 := less (1 - s) s (by linarith) (by linarith) hs1.le
  have h2 := grows (1 - s) s (by linarith) (by linarith) hs1.le
  have h3 := mul_le_mul_of_nonneg_right h2 (F0 s ⟨by linarith, hs1.le⟩)
  have h4 := mul_le_mul_of_nonneg_left h1 (U0 s ⟨by linarith, hs1.le⟩)
  exact le_of_mul_le_mul_left (by nlinarith : s * (U (1 - s) * F s) ≤ s * (U s * F (1 - s))) (by linarith)

/-- Growth that takes half a life: one half of breadth earns nothing, a tenth earns something. No factor holds. -/
theorem half_not_two : let F : ℝ → ℝ := fun _ => 1; let U : ℝ → ℝ := fun x => max 0 (x - 1 / 2)
    (MonotoneOn F (Set.Icc 0 1) ∧ 0 ≤ F 0 ∧ (∀ s t, 0 < s → s ≤ t → t ≤ 1 → s * F t ≤ t * F s) ∧ ∀ s t, 0 < s → s ≤ t → t ≤ 1 → t * U s ≤ s * U t) ∧
    ∀ c : ℝ, c * (U (1 - 1 / 2) * F (1 / 2)) < U (1 - 1 / 10) * F (1 / 10) := by
  intro F U
  refine ⟨⟨fun _ _ _ _ _ => le_rfl, zero_le_one, fun s t _ h _ => by simpa [F] using h, fun s t h0 h _ => ?_⟩, fun c => ?_⟩
  · simp only [U]
    rcases le_total (s - 1 / 2) 0 with h1 | h1
    · rw [max_eq_left h1, mul_zero]; exact mul_nonneg h0.le (le_max_left _ _)
    · rw [max_eq_right h1, max_eq_right (by linarith)]; nlinarith
  · simp only [F, U]; norm_num

section Way
variable {Z : Type*} {r : Z → ℕ → ℝ} {z : ℕ → Z}

/-- Practice of others may cost a way anything: nobody earns more than the best single way still. -/
theorem harm (hr : ∀ x, Monotone (r x)) {N : ℕ} {B : ℝ} (h : ∀ x, ∑ k ∈ Finset.range N, r x k ≤ B) (z : ℕ → Z) {y : ℕ → ℝ} (hy : ∀ t, y t ≤ r (z t) (own z t (z t))) : ∑ t ∈ Finset.range N, y t ≤ B :=
  (Finset.sum_le_sum fun t _ => hy t).trans (one_way hr h z)

/-- All practice is shared, two acts, both curves never fall: to change way earns 3, either way alone 2. -/
theorem help_breaks : let r : Bool → ℕ → ℝ := fun x k => if x then 1 else if k < 1 then 0 else 2
    (∀ x, Monotone (r x)) ∧ (∀ x, ∑ t ∈ Finset.range 2, r x t = 2) ∧ ∑ t ∈ Finset.range 2, r (decide (t = 0)) t = 3 := by
  intro r
  refine ⟨fun x a b hab => ?_, fun x => ?_, ?_⟩
  · cases x
    · simp only [r, Bool.false_eq_true, ite_false]; split_ifs <;> first | omega | norm_num
    · simp [r]
  · cases x <;> simp [r, Finset.sum_range_succ]
  · simp [r, Finset.sum_range_succ]; norm_num

/-- Each way pays once: two ways earn 2 where one earns 1. -/
theorem worse_breaks : let r : Bool → ℕ → ℝ := fun _ k => if k = 0 then 1 else 0
    (∀ x, ∑ k ∈ Finset.range 2, r x k = 1) ∧ earned r (fun t => decide (t = 0)) 2 = 2 := by
  intro r
  refine ⟨fun x => by simp [r], ?_⟩
  have h1 : own (fun t : ℕ => decide (t = 0)) 1 false = 0 := by rw [own_succ]; simp [own]
  have h0 : own (fun t : ℕ => decide (t = 0)) 0 true = 0 := by simp [own]
  rw [earned, Finset.sum_range_succ, Finset.sum_range_one]
  show r true (own _ 0 true) + r false (own _ 1 false) = 2
  rw [h0, h1]; norm_num [r]
end Way

theorem look_cap {p q θ a s : ℝ} (hp : 0 < p) (ha : 0 < a) (ha1 : a ≤ 1) (h : (θ + q * (1 - θ)) / (p * a) * s ≤ 1 / p) : (θ + q * (1 - θ)) * s ≤ 1 := by
  rw [div_mul_eq_mul_div, div_le_div_iff₀ (mul_pos hp ha) hp] at h
  exact (le_of_mul_le_mul_left (by linarith : p * ((θ + q * (1 - θ)) * s) ≤ p * a) hp).trans ha1

/-- `v` is the squared error of the own scale, `u` that of a smaller one, bias and all. -/
theorem weigh {u v : ℝ} (hu : 0 < u) (hv : 0 < v) : let w := v / (u + v); (1 - w) ^ 2 * v + w ^ 2 * u = u * v / (u + v) ∧ u * v / (u + v) < v := by
  intro w
  have h : 0 < u + v := by linarith
  refine ⟨by simp only [w]; field_simp; ring, ?_⟩
  rw [div_lt_iff₀ h]; nlinarith [mul_pos hv hv]

open Classical in
/-- The first good one of the ways drawn; the last if none is. -/
noncomputable def first {Z : Type*} {M : ℕ} (G : Set Z) (ω : Fin M → Z) : ℕ := if h : ∃ i, ∃ hi : i < M, ω ⟨i, hi⟩ ∈ G then Nat.find h else M - 1

lemma first_lt {Z : Type*} {M : ℕ} (hM : 0 < M) (G : Set Z) (ω : Fin M → Z) : first G ω < M := by
  classical
  rw [first]; split_ifs with h
  · exact (Nat.find_spec h).1
  · omega

/-- **One by one.** Draw a way, do it `n` times, keep it for good if its `n`-th act paid `g`, else draw the next. The act at `t` hangs only on what the tries before `t / n` paid. For every `k` at once: with a chance of at least `1 - (1 - ν Good) ^ k` it earns at least `g` in all acts after the first `k n`. -/
theorem one_by_one {Z : Type*} [MeasurableSpace Z] {ν : Measure Z} [IsProbabilityMeasure ν] {r : Z → ℕ → ℝ} (hr : ∀ x, Monotone (r x)) (h0 : ∀ x k, 0 ≤ r x k) {M n N : ℕ} (hn : 0 < n) (hM : 0 < M) {g : ℝ} (hG : MeasurableSet {x | g ≤ r x (n - 1)}) {k : ℕ} (hk : k ≤ M) (hN : k * n ≤ N) :
    1 - (1 - ν {x | g ≤ r x (n - 1)}) ^ k ≤ (Measure.pi fun _ : Fin M => ν) {ω | (N - k * n) * g ≤ earned r (fun t => ω ⟨min (t / n) (first {x | g ≤ r x (n - 1)} ω), (min_le_right _ _).trans_lt (first_lt hM _ ω)⟩) N} := by
  classical
  set G := {x | g ≤ r x (n - 1)} with hGd
  set s : Fin M → Set Z := fun i => if i.1 < k then Gᶜ else Set.univ with hs
  have ms : MeasurableSet (Set.univ.pi s) := MeasurableSet.univ_pi fun i => by simp only [hs]; split_ifs; exacts [hG.compl, MeasurableSet.univ]
  have h1 : (Set.univ.pi s)ᶜ ⊆ {ω : Fin M → Z | (N - k * n) * g ≤ earned r (fun t => ω ⟨min (t / n) (first G ω), (min_le_right _ _).trans_lt (first_lt hM _ ω)⟩) N} := fun ω hω => by
    have hx : ∃ i : Fin M, i.1 < k ∧ ω i ∈ G := by
      by_contra hc; push Not at hc
      refine hω fun i _ => ?_
      simp only [hs]; split_ifs with h
      exacts [hc i h, trivial]
    obtain ⟨i, hik, hi⟩ := hx
    have he : ∃ i, ∃ hi : i < M, ω ⟨i, hi⟩ ∈ G := ⟨i.1, i.2, hi⟩
    have hf : first G ω = Nat.find he := by rw [first, dite_eq_left he]
    have hle : first G ω ≤ i.1 := by rw [hf]; exact Nat.find_min' he ⟨i.2, hi⟩
    have hgood : ω ⟨first G ω, first_lt hM _ ω⟩ ∈ G := by
      have := (Nat.find_spec he).2; simp only [hf]; exact this
    set j := first G ω with hj
    set z : ℕ → Z := fun t => ω ⟨min (t / n) j, (min_le_right _ _).trans_lt (first_lt hM _ ω)⟩ with hz
    have hzt : ∀ t, j * n ≤ t → z t = ω ⟨j, first_lt hM _ ω⟩ := fun t ht => by
      simp only [hz]; congr 2; exact min_eq_right ((Nat.le_div_iff_mul_le hn).2 ht)
    have hjk : j * n + n ≤ k * n := by
      calc _ = (j + 1) * n := by ring
        _ ≤ _ := Nat.mul_le_mul_right n (by omega)
    show (N - k * n) * g ≤ earned r z N
    rw [earned, ← Finset.sum_range_add_sum_Ico _ hN]
    have h7 : (N - k * n) * g ≤ ∑ t ∈ Finset.Ico (k * n) N, r (z t) (own z t (z t)) := by
      calc _ = ∑ _ ∈ Finset.Ico (k * n) N, g := by simp [Nat.cast_sub hN]
        _ ≤ _ := Finset.sum_le_sum fun t ht => by
          have ht' := (Finset.mem_Ico.1 ht).1
          have h9 := own_ge (z := z) (t := t) (x := ω ⟨j, first_lt hM _ ω⟩) (V := Finset.Ico (j * n) (j * n + n)) fun u hu => by
            obtain ⟨hu1, hu2⟩ := Finset.mem_Ico.1 hu
            exact ⟨by omega, hzt u hu1⟩
          rw [Nat.card_Ico, Nat.add_sub_cancel_left] at h9
          rw [hzt t (by omega)]
          exact le_trans (show g ≤ r _ (n - 1) from hgood) (hr _ (by omega))
    have h10 : 0 ≤ ∑ t ∈ Finset.range (k * n), r (z t) (own z t (z t)) := Finset.sum_nonneg fun t _ => h0 _ _
    linarith
  refine le_trans ?_ (measure_mono h1)
  have e : ∏ i : Fin M, ν (s i) = (1 - ν G) ^ k := by
    have e1 : ∀ i : Fin M, ν (s i) = if i.1 < k then 1 - ν G else 1 := fun i => by
      simp only [hs]; split_ifs
      exacts [prob_compl_eq_one_sub hG, measure_univ]
    simp only [e1]
    rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const_one, mul_one]
    congr 1
    rw [Fin.card_filter_val_lt, min_eq_right hk]
  rw [prob_compl_eq_one_sub ms, Measure.pi_pi, e]

/-! ### A ladder with falls -/

section Falls
open Climb
variable {S A : Type} [MeasurableSpace S] [MeasurableSpace A] [MeasurableEq A]

/-- `true` with chance `1 - φ`, whatever is done. -/
noncomputable def coin (φ : ℝ) : Measure Bool := ENNReal.ofReal (1 - φ) • Measure.dirac true + ENNReal.ofReal φ • Measure.dirac false

lemma coin_prob {φ : ℝ} (h0 : 0 ≤ φ) (h1 : φ ≤ 1) : IsProbabilityMeasure (coin φ) := ⟨by
  simp only [coin, add_apply, smul_apply, smul_eq_mul, measure_univ, mul_one]
  rw [← ENNReal.ofReal_add (by linarith) h0]; simp⟩

lemma coin_int {φ : ℝ} (h0 : 0 ≤ φ) (h1 : φ ≤ 1) (f : Bool → ℝ) : ∫ o, f o ∂coin φ = (1 - φ) * f true + φ * f false := by
  have hd : ∀ b : Bool, Integrable f (Measure.dirac b) := fun b => Integrable.of_finite
  rw [coin, integral_add_measure ((hd _).smul_measure ENNReal.ofReal_ne_top) ((hd _).smul_measure ENNReal.ofReal_ne_top), integral_smul_measure, integral_smul_measure, integral_dirac, integral_dirac,
    ENNReal.toReal_ofReal (by linarith), ENNReal.toReal_ofReal h0, smul_eq_mul, smul_eq_mul]

open Classical in
/-- A new thing goes one step up if the coin shows `true`, and all the way down if not. At the top nothing changes. -/
noncomputable def height (K : ℕ) : ∀ t, Past S A Bool t → ℕ
  | 0, _ => 0
  | t + 1, h => if K ≤ height K t h.1 ∨ (h.1, h.2.1) ∈ Same t then height K t h.1 else if h.2.2 = true then height K t h.1 + 1 else 0

lemma height_meas (K : ℕ) : ∀ t, Measurable (height (S := S) (A := A) K t)
  | 0 => measurable_const
  | t + 1 => by
    have h1 := (height_meas K t).comp (past_meas (S := S) (A := A) (O := Bool) t)
    have h2 : MeasurableSet {h : Past S A Bool (t + 1) | h.2.2 = true} := (measurable_snd.comp measurable_snd : Measurable fun h : Past S A Bool (t + 1) => h.2.2) (measurableSet_singleton true)
    exact Measurable.ite ((h1 (measurableSet_Ici (a := K))).union ((same_meas t).preimage (act_meas t))) h1 (Measurable.ite h2 (h1.add_const 1) measurable_const)

/-- **All that `Ladder` asks can be true at once**, with any number of steps and with falls. -/
theorem falls (ν : Measure A) [IsProbabilityMeasure ν] {φ : ℝ} (h0 : 0 ≤ φ) (h1 : φ < 1) (K : ℕ) :
    Ladder (Θ := Unit) (S := S) (fun _ => Kernel.const _ (coin φ)) (law ν) Same 1 (fun _ _ => 1) (fun t x => height K t x.2) (fun _ _ => 0) K (fun _ => 1) (fun _ => 1 - φ) φ := by
  have hP := coin_prob h0 h1.le
  refine ⟨fun t => (height_meas K t).comp measurable_snd, fun _ => measurable_const, fun _ _ => le_rfl, fun _ _ => zero_le_one, fun _ _ _ h => absurd rfl h, fun t x _ a _ => ?_, fun t x hx => ?_, fun t x hx a => ?_, fun t x a o h => ?_⟩
  · exact integral_nonneg fun o => by rw [met]; split_ifs <;> norm_num
  · have mE : MeasurableSet {a | (x.2, a) ∈ Same (S := S) (O := Bool) t} := (same_meas t).preimage measurable_prodMk_left
    have e : ∀ a ∈ {a | (x.2, a) ∈ Same (S := S) (O := Bool) t}ᶜ, ∫ o, met (fun t (x : Unit × Past S A Bool t) => height K t x.2) (fun _ _ => 0) t x (a, o) ∂(Kernel.const ((Unit × Past S A Bool t) × A) (coin φ)) (x, a) = 1 - φ := fun a ha => by
      have hx' : height K t x.2 < K := hx
      have n1 : ¬(K ≤ height K t x.2 ∨ (x.2, a) ∈ Same (S := S) (O := Bool) t) := not_or.2 ⟨not_le.2 hx', ha⟩
      rw [Kernel.const_apply, coin_int h0 h1.le]
      have e1 : met (fun t (x : Unit × Past S A Bool t) => height K t x.2) (fun _ _ => 0) t x (a, true) = 1 := by
        rw [met, ite_eq_left]; show height K t x.2 < height K (t + 1) (x.2, (a, true)); rw [height, ite_eq_right n1, ite_eq_left rfl]; exact Nat.lt_succ_self _
      have e2 : met (fun t (x : Unit × Past S A Bool t) => height K t x.2) (fun _ _ => 0) t x (a, false) = 0 := by
        rw [met, ite_eq_right, ite_self]; show ¬height K t x.2 < height K (t + 1) (x.2, (a, false)); rw [height, ite_eq_right n1, ite_eq_right (by simp)]; exact Nat.not_lt_zero _
      rw [e1, e2]; ring
    rw [setIntegral_congr_fun mE.compl e, setIntegral_const, smul_eq_mul, mul_comm]
  · rw [Kernel.const_apply, coin_int h0 h1.le, coin_int h0 h1.le]
    have e1 : ¬height K (t + 1) (x.2, (a, true)) < height K t x.2 := by
      rw [height]; split_ifs <;> simp_all
    have e2 : (if height K (t + 1) (x.2, (a, false)) < height K t x.2 then (1:ℝ) else 0) ≤ 1 := by split_ifs <;> norm_num
    rw [ite_eq_right e1]; nlinarith
  · have h' : K ≤ height K t x.2 := h
    show K ≤ height K (t + 1) (x.2, (a, o))
    rw [height, ite_eq_left (Or.inl h')]; exact h'
end Falls

end GrowthChecks
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.GrowthChecks.mirror
#print axioms Bamdp.WholeLife.GrowthChecks.half_not_two
#print axioms Bamdp.WholeLife.GrowthChecks.harm
#print axioms Bamdp.WholeLife.GrowthChecks.help_breaks
#print axioms Bamdp.WholeLife.GrowthChecks.worse_breaks
#print axioms Bamdp.WholeLife.GrowthChecks.look_cap
#print axioms Bamdp.WholeLife.GrowthChecks.weigh
#print axioms Bamdp.WholeLife.GrowthChecks.one_by_one
#print axioms Bamdp.WholeLife.GrowthChecks.falls
