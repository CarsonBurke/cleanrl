import BamdpOwnCritic

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnUnbroken
open Gaussian PricedEpisodes OneLine

/-! ### What is told by one act -/

section Told
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y : ℝ}
variable (M : Mind k H Y) {f g : H → ℝ≥0∞}

/-- The mean of `f` over the records after one pay with the key `z` was read. -/
noncomputable def told (z : k → ℝ) (f : H → ℝ≥0∞) (h : H) : ℝ≥0∞ := mean M (asks M z fun _ => f) h

lemma told_mono (h : ∀ h, f h ≤ g h) (z h₀) : told M z f h₀ ≤ told M z g h₀ :=
  lintegral_mono fun _ => mul_le_mul_right (lintegral_mono fun _ => mul_le_mul_right (h _) _) _

lemma ask_meas (hf : Measurable f) (z : k → ℝ) (h : H) : Measurable fun w : k → ℝ => asks M z (fun _ => f) w h := by
  have h1 : Measurable fun q : (k → ℝ) × ℝ => nrm Y (z ⬝ᵥ q.1) q.2 := (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal
  exact (h1.mul (hf.comp ((M.nx_meas z h).comp measurable_snd))).lintegral_prod_right'

lemma told_meas (hf : Measurable f) (z) : Measurable (told M z f) := mean_meas M (asks_meas M z (snd_meas hf))

lemma told_add (hf : Measurable f) (z h) : told M z (fun h => f h + g h) h = told M z f h + told M z g h := by
  have e : ∀ w, asks M z (fun _ h => f h + g h) w h = asks M z (fun _ => f) w h + asks M z (fun _ => g) w h := fun w => by
    simp only [asks, mul_add]
    exact lintegral_add_left ((nrm_meas _).mul (hf.comp (M.nx_meas z h))) _
  simp only [told, mean, e, mul_add]
  exact lintegral_add_left ((M.bel_meas h).mul (ask_meas M hf z h)) _

lemma told_mul {c : ℝ≥0∞} (hc : c ≠ ⊤) (z h) : told M z (fun h => c * f h) h = c * told M z f h := by
  simp only [told, mean, asks, mul_left_comm _ c]
  rw [← lintegral_const_mul' _ _ hc]
  refine lintegral_congr fun w => ?_
  rw [lintegral_const_mul' _ _ hc, mul_left_comm]

lemma told_mean (hY : 0 < Y) {F : (k → ℝ) → H → ℝ≥0∞} (hF : Measurable fun p : (k → ℝ) × H => F p.1 p.2) (z h) : told M z (mean M F) h = mean M (asks M z F) h := by
  have h1 := M.bayes hY (f := fun _ => mean M F) (snd_meas (mean_meas M hF)) h z
  have h2 := M.bayes hY hF h z
  simp only [told, mean, asks] at h1 h2 ⊢
  rw [h1, h2]
  exact lintegral_congr fun y => by rw [bel_const]

lemma told_world (hY : 0 < Y) {φ : (k → ℝ) → ℝ≥0∞} (hφ : Measurable φ) (z h) : told M z (mean M fun w _ => φ w) h = mean M (fun w _ => φ w) h := by
  rw [told_mean M hY (hφ.comp measurable_fst)]
  exact lintegral_congr fun w => congrArg _ (nrm_times (by positivity) _ _)

lemma told_const (hY : 0 < Y) (c : ℝ≥0∞) (z h) : told M z (fun _ => c) h = c := by
  have : ∀ w, asks M z (fun _ _ => c) w h = c := fun w => nrm_times (by positivity) _ _
  simp only [told, mean, this, bel_const]

lemma told_flat (hf : Flat M f) (z) : Flat M (told M z f) := fun h h' s => by
  simp only [told, mean, s.bel M]
  exact lintegral_congr fun w => by rw [asks_level M z (F := fun _ => f) (fun _ => hf) w h h' s]

lemma told_swap (hY : 0 < Y) (hf : Measurable f) (hl : Flat M f) (z x h) : told M z (told M x f) h = told M x (told M z f) h := by
  rw [told, told]
  change told M z (mean M (asks M x fun _ => f)) h = told M x (mean M (asks M z fun _ => f)) h
  rw [told_mean M hY (asks_meas M x (snd_meas hf)), told_mean M hY (asks_meas M z (snd_meas hf))]
  exact lintegral_congr fun w => by rw [asks_swap M hY (snd_meas hf) (fun _ => hl)]

lemma told_sup {f : ℕ → H → ℝ≥0∞} (hf : ∀ n, Measurable (f n)) (hm : Monotone f) (z h) : told M z (fun h => ⨆ n, f n h) h = ⨆ n, told M z (f n) h := by
  have e : ∀ w, asks M z (fun _ h => ⨆ n, f n h) w h = ⨆ n, asks M z (fun _ => f n) w h := fun w => by
    simp only [asks, ENNReal.mul_iSup]
    exact lintegral_iSup (fun n => (nrm_meas _).mul ((hf n).comp (M.nx_meas z h))) fun a b hab y => mul_le_mul_right (hm hab _) _
  simp only [told, mean, e, ENNReal.mul_iSup]
  exact lintegral_iSup (fun n => (M.bel_meas h).mul (ask_meas M (hf n) z h)) fun a b hab w => mul_le_mul_right (lintegral_mono fun y => mul_le_mul_right (hm hab _) _) _

/-- What doesn't grow in the mean, whatever is told. -/
structure Fair (f : H → ℝ≥0∞) : Prop where
  meas : Measurable f
  told : ∀ z h, told M z f h ≤ f h

variable {M}
lemma Fair.add (hf : Fair M f) (hg : Fair M g) : Fair M fun h => f h + g h := ⟨hf.meas.add hg.meas, fun z h => (told_add M hf.meas z h).le.trans (add_le_add (hf.told z h) (hg.told z h))⟩
lemma Fair.mul (hf : Fair M f) {c : ℝ≥0∞} (hc : c ≠ ⊤) : Fair M fun h => c * f h := ⟨hf.meas.const_mul _, fun z h => (told_mul M hc z h).le.trans (mul_le_mul_right (hf.told z h) _)⟩
lemma fair_const (hY : 0 < Y) (c : ℝ≥0∞) : Fair M fun _ => c := ⟨measurable_const, fun z h => (told_const M hY c z h).le⟩
lemma fair_world (hY : 0 < Y) {φ : (k → ℝ) → ℝ≥0∞} (hφ : Measurable φ) : Fair M (mean M fun w _ => φ w) := ⟨mean_meas M (hφ.comp measurable_fst), fun z h => (told_world M hY hφ z h).le⟩
lemma fair_sum (hY : 0 < Y) {ι : Type*} (s : Finset ι) {f : ι → H → ℝ≥0∞} (hf : ∀ i, Fair M (f i)) : Fair M fun h => ∑ i ∈ s, f i h := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using fair_const hY 0
  | insert a s ha ih => simpa only [sum_insert ha] using (hf a).add ih
end Told

/-! ### A body with places -/

/-- **A body with places**, in one unbroken life. From the place `x` the act `u` and a kick `o` of chance `p x u o` lead to `move x u o`, and a pay is read whose key is `key x u o`. `lack w x u` is what the act loses there against the best told the world `w`: any function that isn't negative. The moves are known, `w` is not. -/
structure Land (k X U O : Type*) [Fintype O] where
  p : X → U → O → ℝ
  move : X → U → O → X
  key : X → U → O → k → ℝ
  lack : (k → ℝ) → X → U → ℝ≥0∞
  nn : ∀ x u o, 0 ≤ p x u o
  one : ∀ x u, ∑ o, p x u o = 1
  mlack : ∀ x u, Measurable fun w => lack w x u

section Life
variable {k H X U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [Fintype O] {Y : ℝ}
variable (B : Land k X U O) (M : Mind k H Y) {f g : X → H → ℝ≥0∞}

lemma Land.all (x u) : ∑ o, ENNReal.ofReal (B.p x u o) = 1 := by rw [← ENNReal.ofReal_sum_of_nonneg fun o _ => B.nn x u o, B.one, ENNReal.ofReal_one]

/-- What the act `u` loses at `x`, in the mean by what is believed. -/
noncomputable def miss (x : X) (h : H) (u : U) : ℝ≥0∞ := mean M (fun w _ => B.lack w x u) h

/-- The mean of `f` over the place and the record after the act `u`. -/
noncomputable def step (f : X → H → ℝ≥0∞) (x : X) (h : H) (u : U) : ℝ≥0∞ := ∑ o, ENNReal.ofReal (B.p x u o) * told M (B.key x u o) (f (B.move x u o)) h

/-- **What the best plan loses** in `n` acts from the place `x` and the record `h`: each act by the best answer to all that was told before it. -/
noncomputable def best : ℕ → X → H → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, x, h => ⨅ u, miss B M x h u + step B M (best n) x h u

/-- The mean, over an agent's life of `n` acts from `(x, h)` after `t`, of the sum of `c`. -/
noncomputable def tally (act : ℕ → X → H → U) (c : ℕ → X → H → ℝ≥0∞) : ℕ → ℕ → X → H → ℝ≥0∞
  | 0, _, _, _ => 0
  | n + 1, t, x, h => c t x h + step B M (tally act c n (t + 1)) x h (act t x h)

/-- What an agent loses in `n` acts from `(x, h)`, `t` acts done. -/
noncomputable def lost (act : ℕ → X → H → U) : ℕ → ℕ → X → H → ℝ≥0∞ := tally B M act fun t x h => miss B M x h (act t x h)

variable {B M} {act : ℕ → X → H → U}

lemma step_mono (h : ∀ x h, f x h ≤ g x h) (x h₀ u) : step B M f x h₀ u ≤ step B M g x h₀ u := sum_le_sum fun _ _ => mul_le_mul_right (told_mono M (h _) _ _) _

lemma step_add (hf : ∀ x, Measurable (f x)) (x h u) : step B M (fun x h => f x h + g x h) x h u = step B M f x h u + step B M g x h u := by
  simp only [step, told_add M (hf _), mul_add, sum_add_distrib]

lemma step_mul {c : ℝ≥0∞} (hc : c ≠ ⊤) (x h u) : step B M (fun x h => c * f x h) x h u = c * step B M f x h u := by
  simp only [step, told_mul M hc, mul_left_comm _ c, mul_sum]

/-- What doesn't hang on the place, and doesn't grow in the mean, doesn't grow by an act. -/
lemma step_fair {f : H → ℝ≥0∞} (hf : Fair M f) (x h) (u : U) : step B M (fun _ => f) x h u ≤ f h := by
  calc _ ≤ ∑ o, ENNReal.ofReal (B.p x u o) * f h := sum_le_sum fun _ _ => mul_le_mul_right (hf.told _ _) _
    _ = f h := by rw [← sum_mul, B.all, one_mul]

lemma step_meas (hf : ∀ x, Measurable (f x)) (x) (u : U) : Measurable fun h => step B M f x h u := Finset.measurable_sum _ fun _ _ => (told_meas M (hf _) _).const_mul _

lemma step_sup {f : ℕ → X → H → ℝ≥0∞} (hf : ∀ n x, Measurable (f n x)) (hm : Monotone f) (x h) (u : U) : step B M (fun x h => ⨆ n, f n x h) x h u = ⨆ n, step B M (f n) x h u := by
  simp only [step]
  have e : ∀ o, ENNReal.ofReal (B.p x u o) * told M (B.key x u o) (fun h => ⨆ n, f n (B.move x u o) h) h = ⨆ n, ENNReal.ofReal (B.p x u o) * told M (B.key x u o) (f n (B.move x u o)) h := fun o => by
    rw [told_sup M (fun n => hf n _) (fun a b hab => hm hab _), ENNReal.mul_iSup]
  simp only [e]
  exact ENNReal.finsetSum_iSup_of_monotone fun o a b hab => mul_le_mul_right (told_mono M (fun h => hm hab _ h) _ _) _

lemma miss_meas (x) (u : U) : Measurable fun h => miss B M x h u := mean_meas M ((B.mlack x u).comp measurable_fst)

lemma miss_told (hY : 0 < Y) (z x) (u : U) (h) : told M z (fun h => miss B M x h u) h = miss B M x h u := told_world M hY (B.mlack x u) z h

lemma miss_flat (x) (u : U) : Flat M fun h => miss B M x h u := fun h h' s => by simp only [miss, mean, s.bel M]

lemma best_meas [Countable U] (n) : ∀ x, Measurable (best B M n x) := by
  induction n with
  | zero => exact fun _ => measurable_const
  | succ n ih => exact fun x => Measurable.iInf fun u => (miss_meas x u).add (step_meas ih x u)

lemma best_flat (n) : ∀ x, Flat M (best B M n x) := by
  induction n with
  | zero => exact fun _ _ _ _ => rfl
  | succ n ih => exact fun x h h' s => iInf_congr fun u => congrArg₂ (· + ·) (miss_flat x u h h' s) (Finset.sum_congr rfl fun o _ => by rw [told_flat M (ih _) _ h h' s])

/-- **More on record never makes the best plan lose more**, in the mean, from one and the same place. -/
lemma best_fair (hY : 0 < Y) (hV : ∀ n x, Measurable (best B M n x)) (n) : ∀ x, Fair M (best B M n x) := by
  induction n with
  | zero => exact fun _ => fair_const hY 0
  | succ n ih =>
    refine fun x => ⟨hV _ x, fun z h => le_iInf fun u => (told_mono M (fun h => iInf_le _ u) z h).trans ?_⟩
    rw [told_add M (miss_meas x u), miss_told hY]
    refine add_le_add le_rfl ?_
    have e : ∀ s : Finset O, told M z (fun h => ∑ o ∈ s, ENNReal.ofReal (B.p x u o) * told M (B.key x u o) (best B M n (B.move x u o)) h) h
        = ∑ o ∈ s, ENNReal.ofReal (B.p x u o) * told M z (told M (B.key x u o) (best B M n (B.move x u o))) h := fun s => by
      classical
      induction s using Finset.induction_on with
      | empty => simpa using told_const M hY 0 z h
      | insert a s ha i => simp only [sum_insert ha]; rw [told_add M ((told_meas M (hV n _) _).const_mul _), i, told_mul M ENNReal.ofReal_ne_top]
    refine (e univ).le.trans (sum_le_sum fun o _ => mul_le_mul_right ?_ _)
    rw [told_swap M hY (hV n _) (best_flat n _)]
    exact told_mono M (fun h => (ih _).told z h) _ _

lemma best_up (n) : ∀ x h, best B M n x h ≤ best B M (n + 1) x h := by
  induction n with
  | zero => exact fun _ _ => zero_le
  | succ n ih => exact fun x h => iInf_mono fun u => add_le_add le_rfl (step_mono ih x h u)

lemma best_mono {n m : ℕ} (hn : n ≤ m) (x h) : best B M n x h ≤ best B M m x h := monotone_nat_of_le_succ (f := fun n => best B M n x h) (fun n => best_up n x h) hn

lemma best_le (n) : ∀ t x h, best B M n x h ≤ lost B M act n t x h := by
  induction n with
  | zero => exact fun _ _ _ => le_rfl
  | succ n ih => exact fun t x h => (iInf_le _ (act t x h)).trans (add_le_add le_rfl (step_mono (ih (t + 1)) x h _))

lemma tally_mono {c d : ℕ → X → H → ℝ≥0∞} (h : ∀ t x h, c t x h ≤ d t x h) (n) : ∀ t x h, tally B M act c n t x h ≤ tally B M act d n t x h := by
  induction n with
  | zero => exact fun _ _ _ => le_rfl
  | succ n ih => exact fun t x h' => add_le_add (h t x h') (step_mono (ih _) x h' _)

lemma tally_up {c : ℕ → X → H → ℝ≥0∞} (n) : ∀ t x h, tally B M act c n t x h ≤ tally B M act c (n + 1) t x h := by
  induction n with
  | zero => exact fun _ _ _ => zero_le
  | succ n ih => exact fun t x h' => add_le_add le_rfl (step_mono (ih _) x h' _)

lemma tally_le {c : ℕ → X → H → ℝ≥0∞} {n m : ℕ} (hn : n ≤ m) (t x h) : tally B M act c n t x h ≤ tally B M act c m t x h := monotone_nat_of_le_succ (f := fun n => tally B M act c n t x h) (fun n => tally_up n t x h) hn

/-- A life cut in two. -/
lemma tally_cut {c : ℕ → X → H → ℝ≥0∞} {F : H → ℝ≥0∞} (hF : Fair M F) (n) {m : ℕ} : ∀ {t : ℕ}, (∀ x h, tally B M act c m (t + n) x h ≤ F h) → ∀ x h, tally B M act c (n + m) t x h ≤ tally B M act c n t x h + F h := by
  induction n with
  | zero => intro t ht x h; rw [Nat.zero_add, tally, zero_add]; exact ht x h
  | succ n ih =>
    intro t ht x h
    have e : n + 1 + m = (n + m) + 1 := by omega
    rw [e, tally, tally, add_assoc]
    refine add_le_add le_rfl ((step_mono (fun x h => (ih (t := t + 1) (by rw [show t + 1 + n = t + (n + 1) by omega]; exact ht) x h).trans (add_comm _ _).le) x h _).trans ?_)
    rw [step_add (f := fun _ => F) fun _ => hF.meas, add_comm]
    exact add_le_add le_rfl (step_fair hF x h _)
end Life
end OwnUnbroken
end Bamdp
