import BamdpLists

/-!
# A reading of `BamdpLists`

* `Class`, `Takes`, `near_by_class`: what the way from one belief at a time to a whole life asks of a class of plans, whatever the plans are. Three things of the least the class loses (`Class`), one of the agent (`Takes`: what is left of its plan is in the class again, but for a part in `m`), and one of the body (`Meets`). The factor is `6 (1 + e) R`.
* `class_of`: plans that go only by what they themselves were told have a loss in each world, and for any family of such plans a plan begun later loses as much in the mean, exactly. So that part of `Class` is free for them. A plan that asks what is believed at its start isn't one of these.
* `lists_class`, `lists_near`: lists are such a class, with 12 for the 15 of `near_by_shares`. `tree_class`: so are the plans that branch on all they are told, of any one depth.
* `parabola_shares`: a body that shares. One hidden number `v`; the way `u` pays `u v - u² / 4` and tells `v` in proportion to `u`; the best pay is `v²`. From every belief a list of one way, over and over, will do, with `R = 18 D + 3` for `δ = 1 / D`: free of the belief, the noise, the length. `parabola_near`: so there lists chosen anew are within a constant times `log₂ N + 3` of any agent.
* `not_asked`: the agent of `hint` doesn't ask with ANY number of episodes by the mean at the end of its lists, nor with any `e`, if the hint costs more than a few small terms. So it isn't for want of being told `N`, nor for ties.

Not here: a body with a kink in its best pay (to stay or to go) that shares; whether the log in `parabola_near` is needed.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace Lists
namespace Checks
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone OneLine

/-! ### Any class of plans -/

section Any
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}

/-- **What is asked of a class of plans**, by `W X h`, the least that one of them loses from the record `h` with `X` episodes by the mean at its end. `later`: begun after something else was told, it loses no more in the mean. -/
structure Class (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (W : ℕ → H → ℝ≥0∞) : Prop where
  meas : ∀ X, Measurable (W X)
  later : ∀ X h a, next B M (W X) h a ≤ W X h
  mono : ∀ X h, W X h ≤ W (X + 1) h

/-- **The agent**: it lives the first way of a plan that is the least of the class within a part in `(m + 1) / e`, and what is left of that plan, `G`, is itself no worse than the class, but for a part in `(m + 1) / 2`. -/
def Takes (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (W : ℕ → H → ℝ≥0∞) (e : ℝ≥0) (act : ℕ → H → U) : Prop :=
  ∀ m h, ∃ G : H → ℝ≥0∞, lacks B M top h (act m h) + next B M G h (act m h) ≤ (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * W (m + 1) h ∧ ∀ h', W (m + 1 + 1) h' ≤ (1 + 2 * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * G h'

/-- **What is asked of the body**, at one belief at a time. -/
def Meets (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (W : ℕ → H → ℝ≥0∞) (δ R : ℝ≥0∞) (S : ℕ) : Prop :=
  ∀ m : ℕ, 0 < m → m ≤ S → ∀ h, W m h ≤ R * ahead B M top m 0 h + δ * (m * cert B M top h)

variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {W : ℕ → H → ℝ≥0∞} {act : ℕ → H → U} {e : ℝ≥0} {δ R : ℝ≥0∞}

lemma Class.up (c : Class B M top W) {X X' : ℕ} (hX : X ≤ X') (h) : W X h ≤ W X' h := monotone_nat_of_le_succ (f := fun X => W X h) (fun X => c.mono X h) hX

theorem class_rolls (hY : 0 < Y) (c : Class B M top W) (hl : Takes B M top W e act) (n s h) :
    lost B M top act n s h ≤ W (s + 1) h + ∑ j ∈ range n, rate 0 e * ((s + j + 1 : ℕ) : ℝ≥0∞)⁻¹ * W (s + j + 1) h := by
  have ct : ∀ m : ℕ, (rate 0 e : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := fun m => ENNReal.mul_ne_top ENNReal.coe_ne_top (ENNReal.inv_ne_top.2 (by exact_mod_cast Nat.succ_ne_zero m))
  refine fold hY (T := fun m => W (m + 1)) (D := fun m h => rate 0 e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * W (m + 1) h) (fun m => (c.meas _).const_mul _)
    (fun m h a => (next_mul B M (ct m) h a).le.trans (mul_le_mul_right (c.later _ h a) _)) (fun m h => ?_) n s h
  obtain ⟨G, hG, h1⟩ := hl m h
  set X : ℝ≥0∞ := ((m + 1 : ℕ) : ℝ≥0∞) with hX
  have X0 : X ≠ 0 := by simp [hX]
  have i1 : X⁻¹ ≤ 1 := ENNReal.inv_le_one.2 (by rw [hX]; exact_mod_cast Nat.succ_le_succ (Nat.zero_le m))
  have c2 : 1 + 2 * X⁻¹ ≠ ⊤ := by finiteness
  have r := rate_ok 0 e i1
  rw [Nat.cast_zero, add_zero] at r
  calc _ ≤ lacks B M top h (act m h) + (1 + 2 * X⁻¹) * next B M G h (act m h) := add_le_add le_rfl ((next_mono B M h1 h _).trans (next_mul B M c2 h _).le)
    _ ≤ (1 + 2 * X⁻¹) * (lacks B M top h (act m h) + next B M G h (act m h)) := by rw [mul_add]; exact add_le_add (le_mul_of_one_le_left' le_self_add) le_rfl
    _ ≤ (1 + 2 * X⁻¹) * ((1 + e * X⁻¹) * W (m + 1) h) := mul_le_mul_right hG _
    _ ≤ (1 + rate 0 e * X⁻¹) * W (m + 1) h := by rw [← mul_assoc]; exact mul_le_mul_left r _
    _ = _ := by rw [add_mul, one_mul]

theorem class_again (hY : 0 < Y) (c : Class B M top W) (hl : Takes B M top W e act) {m : ℕ} (hm : 0 < m) (h) : lost B M top act m m h ≤ 3 * (1 + e) * W (2 * m) h := by
  have h1 : ∀ j ∈ range m, (rate 0 e : ℝ≥0∞) * ((m + j + 1 : ℕ) : ℝ≥0∞)⁻¹ * W (m + j + 1) h ≤ rate 0 e * (m : ℝ≥0∞)⁻¹ * W (2 * m) h := fun j hj => by
    have := mem_range.1 hj
    exact mul_le_mul' (mul_le_mul_right (ENNReal.inv_le_inv.2 (by exact_mod_cast (by omega : m ≤ m + j + 1))) _) (c.up (by omega) h)
  refine (class_rolls hY c hl m m h).trans ((add_le_add (c.up (X' := 2 * m) (by omega) h) (sum_le_sum h1)).trans (le_of_eq ?_))
  have m0 : (m : ℝ≥0∞) ≠ 0 := by exact_mod_cast hm.ne'
  rw [sum_const, card_range, nsmul_eq_mul, show (m : ℝ≥0∞) * (rate 0 e * (m : ℝ≥0∞)⁻¹ * W (2 * m) h) = (m * (m : ℝ≥0∞)⁻¹) * (rate 0 e * W (2 * m) h) by ring, ENNReal.mul_inv_cancel m0 (ENNReal.natCast_ne_top m), one_mul, OneLine.rate]
  push_cast; ring

lemma class_block (hY : 0 < Y) (ht : Measurable top) (c : Class B M top W) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m))
    (hR : R ≠ ⊤) (hδ : δ ≠ ⊤) (hl : Takes B M top W e act) {S : ℕ} (hS : Meets B M top W δ R S) {m : ℕ} (hm : 0 < m) (hmS : 2 * m ≤ S) (h : H) :
    m * rest B M top act (2 * m) 0 h ≤ along B M act (lost B M top act m m) m 0 h ∧
      along B M act (lost B M top act m m) m 0 h ≤ 3 * (1 + e) * (R * ahead B M top (2 * m) 0 h + 2 * δ * (m * rest B M top act m 0 h)) := by
  constructor
  · rw [two_mul, rest_cut, Nat.zero_add, ← along_mul (ENNReal.natCast_ne_top _)]
    exact along_mono (fun h => rest_lost hY ht m m h) m 0 h
  have h1 : ∀ h, lost B M top act m m h ≤ 3 * (1 + e) * (R * ahead B M top (2 * m) 0 h + 2 * δ * (m * cert B M top h)) := fun h => by
    refine (class_again hY c hl hm h).trans ((mul_le_mul_right (hS (2 * m) (by omega) hmS h) _).trans (le_of_eq ?_))
    push_cast; ring
  have c6 : 3 * (1 + (e : ℝ≥0∞)) ≠ ⊤ := by finiteness
  refine (along_mono h1 m 0 h).trans ?_
  rw [along_mul c6, along_add ha ((hA _).const_mul R), along_mul hR, along_mul (ENNReal.mul_ne_top ENNReal.ofNat_ne_top hδ), along_mul (ENNReal.natCast_ne_top _), rest_along]
  gcongr
  exact along_down (ahead_next hY ht ENNReal.zero_ne_top hA _) m 0 h

theorem by_class (hY : 0 < Y) (ht : Measurable top) (c : Class B M top W) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m))
    (hR : R ≠ ⊤) (h1R : 1 ≤ R) (hδ : 48 * (1 + e) * δ ≤ 1) (hl : Takes B M top W e act) (n : ℕ) (hS : Meets B M top W δ R (2 ^ n)) (h : H) :
    lost B M top act (2 ^ n) 0 h ≤ 6 * (1 + e) * R * ∑ i ∈ range (n + 1), ahead B M top (2 ^ i) 0 h := by
  have dt : δ ≠ ⊤ := by rintro rfl; rw [ENNReal.mul_top (by simp)] at hδ; exact absurd hδ (by simp)
  set b : ℕ → ℝ≥0∞ := fun i => along B M act (lost B M top act (2 ^ i) (2 ^ i)) (2 ^ i) 0 h with hb
  set x : ℕ → ℝ≥0∞ := fun i => (2 ^ i : ℕ) * rest B M top act (2 ^ i) 0 h with hx
  have B0 := fun i (hi : i < n) => class_block (B := B) (M := M) hY ht c hA ha hR dt hl hS (pow_pos two_pos i) (by rw [← pow_succ']; exact Nat.pow_le_pow_right two_pos hi) h
  have h1 : ∀ i < n, x (i + 1) ≤ 2 * b i := fun i hi => by
    refine le_trans (le_of_eq ?_) (mul_le_mul_right (B0 i hi).1 2)
    simp only [hx]; rw [show 2 ^ (i + 1) = 2 * 2 ^ i by ring]; push_cast; ring
  have h2 : ∀ i < n, b i ≤ 3 * (1 + e) * R * ahead B M top (2 ^ (i + 1)) 0 h + x i / 8 := fun i hi => by
    refine (B0 i hi).2.trans ?_
    rw [mul_add, ← mul_assoc _ R, show 2 * 2 ^ i = 2 ^ (i + 1) by ring]
    refine add_le_add le_rfl ?_
    rw [ENNReal.le_div_iff_mul_le (Or.inl (by norm_num)) (Or.inl (by norm_num))]
    calc _ = (48 * (1 + e) * δ) * x i := by simp only [hx]; ring
      _ ≤ _ := mul_le_of_le_one_left' hδ
  have h3 : lost B M top act (2 ^ n) 0 h = lost B M top act 1 0 h + ∑ i ∈ range n, b i := by
    clear hS B0 h1 h2
    clear_value x
    induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, ← add_assoc, ← ih, show 2 ^ (n + 1) = 2 ^ n + 2 ^ n by ring, lost_cut ht ha, Nat.zero_add]
  have e1 : ahead B M top (2 ^ 0) 0 h = cert B M top h := by
    change (⨅ u, lacks B M top h u + next B M (ahead B M top 0 0) h u) = ⨅ u, _
    refine iInf_congr fun u => ?_
    have : ahead B M top 0 0 = fun _ => 0 := funext fun h => zero_mul _
    rw [this, next_const B M hY, add_zero]
  have h4 : lost B M top act 1 0 h ≤ 2 * (1 + e) * R * cert B M top h := by
    obtain ⟨G, hG, -⟩ := hl 0 h
    have e2 : lost B M top act 1 0 h = lacks B M top h (act 0 h) := by
      rw [lost]; have : lost B M top act 0 (0 + 1) = fun _ => 0 := rfl
      rw [this, next_const B M hY, add_zero]
    rw [e2]
    have h5 := hS 1 one_pos Nat.one_le_two_pow h
    rw [show ahead B M top 1 0 h = cert B M top h from e1, Nat.cast_one, one_mul] at h5
    have d1 : δ ≤ R := le_trans (le_trans (le_mul_of_one_le_left' (by rw [mul_add, mul_one]; exact le_trans (by norm_num) le_self_add)) hδ) h1R
    refine le_self_add.trans (hG.trans ((mul_le_mul_right (h5.trans (add_le_add le_rfl (mul_le_mul_left d1 _))) _).trans (le_of_eq ?_)))
    push_cast; rw [inv_one]; ring
  have h5 : x 0 / 4 ≤ cert B M top h := by
    refine le_trans ?_ (rest_le (act := act) (B := B) (M := M) hY ht (2 ^ 0) 0 h)
    simp only [hx, pow_zero, Nat.cast_one, one_mul]
    exact ENNReal.div_le_of_le_mul (le_mul_of_one_le_right' (by norm_num))
  have h6 := le_self_add.trans (halves n h1 h2)
  rw [h3, sum_range_succ', e1]
  calc _ ≤ 2 * (1 + e) * R * cert B M top h + (2 * ∑ i ∈ range n, 3 * (1 + e) * R * ahead B M top (2 ^ (i + 1)) 0 h + cert B M top h) := add_le_add h4 (h6.trans (add_le_add le_rfl h5))
    _ = 6 * (1 + e) * R * ∑ i ∈ range n, ahead B M top (2 ^ (i + 1)) 0 h + (2 * (1 + e) * R + 1) * cert B M top h := by rw [← mul_sum]; ring
    _ ≤ 6 * (1 + e) * R * ∑ i ∈ range n, ahead B M top (2 ^ (i + 1)) 0 h + 6 * (1 + e) * R * cert B M top h := by
        have : 2 * (1 + (e : ℝ≥0∞)) * R + 1 ≤ 6 * (1 + e) * R := by
          calc _ ≤ 2 * (1 + (e : ℝ≥0∞)) * R + (1 + e) * R := add_le_add le_rfl (one_le_mul le_self_add h1R)
            _ = 3 * (1 + e) * R := by ring
            _ ≤ _ := by gcongr; norm_num
        gcongr
    _ = _ := by ring

/-- **Beside any agent, for any class of plans.** Nothing else about lists is used in `near_by_shares`. -/
theorem near_by_class (hY : 0 < Y) (ht : Measurable top) (c : Class B M top W) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m))
    (hR : R ≠ ⊤) (h1R : 1 ≤ R) (hδ : 48 * (1 + e) * δ ≤ 1) (hl : Takes B M top W e act) {N : ℕ} (hN : 0 < N) (hS : Meets B M top W δ R (2 * N)) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 6 * (1 + e) * R * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have ha' : ∀ m, Measurable ((fun m => σ' (N - 1 - m)) m) := fun m => hσ' _
  have e1 := lost_is (B := B) (M := M) hY ht ha' N N le_rfl h
  simp only [lose_run N N le_rfl] at e1
  rw [lost_is hY ht ha N N le_rfl, e1, Nat.sub_self]
  set V := lost B M top (fun m => σ' (N - 1 - m)) N 0 h with hV
  set n := Nat.log 2 N
  have n1 : 2 ^ n ≤ N := Nat.pow_log_le_self 2 hN.ne'
  have n2 : N ≤ 2 ^ (n + 1) := (Nat.lt_pow_succ_log_self (by norm_num) N).le
  have h1 : ∀ i ≤ n, ahead B M top (2 ^ i) 0 h ≤ V := fun i hi => by
    refine (ahead_any (B := B) (M := M) ht ha' ENNReal.zero_ne_top (2 ^ i) 0 h).trans ?_
    rw [zero_mul, add_zero]
    exact lost_mono' ((Nat.pow_le_pow_right (by norm_num) hi).trans n1) 0 h
  refine (lost_mono' n2 0 h).trans ((by_class hY ht c hA ha hR h1R hδ hl (n + 1) (fun m hm hS' => hS m hm (hS'.trans (by rw [pow_succ']; omega))) h).trans ?_)
  rw [mul_assoc _ ((n + 3 : ℕ) : ℝ≥0∞)]
  refine mul_le_mul_right ?_ _
  rw [sum_range_succ]
  have h2 : ∑ i ∈ range (n + 1), ahead B M top (2 ^ i) 0 h ≤ (n + 1 : ℕ) * V := by
    refine (sum_le_sum fun i hi => h1 i (Nat.lt_succ_iff.1 (mem_range.1 hi))).trans (le_of_eq ?_)
    rw [sum_const, card_range, nsmul_eq_mul]
  have h3 : ahead B M top (2 ^ (n + 1)) 0 h ≤ V + V := by
    rw [show 2 ^ (n + 1) = 2 ^ n + 2 ^ n by ring]
    exact (ahead_double hY ht hA _ _ h).trans (add_le_add (h1 n le_rfl) (h1 n le_rfl))
  refine (add_le_add h2 h3).trans (le_of_eq ?_)
  push_cast; ring

/-- **Plans that go by what they themselves were told.** Each has a loss `F X i w` in each world `w`, wherever it is begun. Then whatever was told before, by something else, each loses exactly as much in the mean, and the least of them no more. -/
theorem class_of {ι : Type*} (hY : 0 < Y) {F : ℕ → ι → (k → ℝ) → ℝ≥0∞} (hF : ∀ X i, Measurable (F X i)) (X : ℕ) (h : H) (a : U) :
    (∀ i, next B M (mean M fun w _ => F X i w) h a = mean M (fun w _ => F X i w) h) ∧ next B M (fun h => ⨅ i, mean M (fun w _ => F X i w) h) h a ≤ ⨅ i, mean M (fun w _ => F X i w) h := by
  have e : ∀ i, next B M (mean M fun w _ => F X i w) h a = mean M (fun w _ => F X i w) h := fun i => by
    rw [next_mean B M hY ((hF X i).comp measurable_fst), after]
    simp only [tell_world hY]
    rw [← sum_mul, chances, one_mul]; rfl
  exact ⟨e, le_iInf fun i => (next_mono B M (fun h => iInf_le _ i) h a).trans (e i).le⟩

theorem lists_class (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (hW : ∀ X : ℕ, Measurable (listed B M top X)) : Class B M top (fun X => listed B M top X) where
  meas := hW
  later X := listed_next hY ht hc (ENNReal.natCast_ne_top X)
  mono X h := listed_mono (by exact_mod_cast Nat.le_succ X) h

lemma lists_takes (hY : 0 < Y) (ht : Measurable top) (hl : Lives B M top e act) : Takes B M top (fun X => listed B M top X) e act := fun m h => by
  obtain ⟨l, hl⟩ := hl m h
  refine ⟨plan B M top l (m + 1 : ℕ), hl, fun h' => ?_⟩
  set X : ℝ≥0∞ := ((m + 1 : ℕ) : ℝ≥0∞) with hX
  have X0 : X ≠ 0 := by simp [hX]
  have Xt : X ≠ ⊤ := ENNReal.natCast_ne_top _
  refine (listed_any hY ht (ENNReal.natCast_ne_top _) l h').trans (le_trans (plan_mono (le_of_eq ?_) l h') (plan_scale (by finiteness) le_self_add X l h'))
  rw [add_mul, one_mul, mul_assoc, ENNReal.inv_mul_cancel X0 Xt, mul_one, hX]; push_cast; ring

lemma lists_meets (hY : 0 < Y) (ht : Measurable top) {S : ℕ} (hS : Shares B M top δ R S) : Meets B M top (fun X => listed B M top X) (2 * δ) (2 * R) S := fun m hm hmS h =>
  (listed_shares hY ht hS hm hmS h).trans (le_of_eq (by ring))

/-- `near_by_shares` with 12 for 15. -/
theorem lists_near (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (hW : ∀ X : ℕ, Measurable (listed B M top X)) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m))
    (hR : R ≠ ⊤) (h1R : 1 ≤ R) (hδ : 96 * (1 + e) * δ ≤ 1) (hl : Lives B M top e act) {N : ℕ} (hN : 0 < N) (hS : Shares B M top δ R (2 * N)) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 12 * (1 + e) * R * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  refine (near_by_class hY ht (lists_class hY ht hc hW) hA ha (ENNReal.mul_ne_top ENNReal.ofNat_ne_top hR) (h1R.trans (le_mul_of_one_le_left' (by norm_num))) (le_trans (le_of_eq (by ring)) hδ) (lists_takes hY ht hl) hN (lists_meets hY ht hS) hσ' h).trans (le_of_eq (by ring))

/-- Plans that branch on all they are told, `d + 1` episodes deep. -/
theorem tree_class (hY : 0 < Y) (ht : Measurable top) (hW : ∀ d (X : ℕ), Measurable (ahead B M top d X)) (d : ℕ) (hl : OneLine.Lives B M top (fun _ => d) e act) :
    Class B M top (fun X => ahead B M top (d + 1) X) ∧ Takes B M top (fun X => ahead B M top (d + 1) X) e act := by
  have far : ∀ (X : ℕ) h, ahead B M top (d + 1) X h ≤ ahead B M top d (X + 1 : ℕ) h := fun X h => by
    have := ahead_far (B := B) (M := M) (top := top) hY ht d 1 (X := X) (ENNReal.natCast_ne_top _) h
    push_cast at this ⊢; exact this
  refine ⟨⟨hW _, fun X => ahead_next hY ht (ENNReal.natCast_ne_top _) (fun d => hW d X) _, fun X h => ahead_mono (by exact_mod_cast Nat.le_succ X) _ h⟩, fun m h => ⟨ahead B M top d (m + 1 : ℕ), hl m h, fun h' => ?_⟩⟩
  set X : ℝ≥0∞ := ((m + 1 : ℕ) : ℝ≥0∞) with hX
  have X0 : X ≠ 0 := by simp [hX]
  have Xt : X ≠ ⊤ := ENNReal.natCast_ne_top _
  refine (far _ h').trans (le_trans (ahead_mono (le_of_eq ?_) d h') (ahead_scale (by finiteness) le_self_add X d h'))
  rw [add_mul, one_mul, mul_assoc, ENNReal.inv_mul_cancel X0 Xt, mul_one, hX]; push_cast; ring
end Any

/-! ### A body that shares -/

section Agents
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ} {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ}

/-- As `there_is_one`, for countably many ways. -/
theorem there_is_one_of_many [Countable U] [Nonempty U] (ht : Measurable top) {e : ℝ≥0} (he : 0 < e) (h0 : ∀ h, cert B M top h ≠ 0) (hf : ∀ (X : ℕ) h, listed B M top X h ≠ ⊤) : ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Lives B M top e act := by
  classical
  obtain ⟨a, sa⟩ := exists_surjective_nat (U × List U)
  have hc := cert_meas_of (B := B) (M := M) ht
  have ex : ∀ m h, ∃ i, plan B M top ((a i).1 :: (a i).2) (m + 1 : ℕ) h ≤ (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * listed B M top (m + 1 : ℕ) h := fun m h => by
    have l0 : listed B M top (m + 1 : ℕ) h ≠ 0 := fun k => h0 h (le_antisymm ((le_iInf fun p : U × List U => (iInf_le _ p.1).trans le_self_add).trans k.le) zero_le)
    have h2 : listed B M top (m + 1 : ℕ) h < (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * listed B M top (m + 1 : ℕ) h := by
      rw [add_mul, one_mul]
      exact ENNReal.lt_add_right (hf _ h) (mul_ne_zero (mul_ne_zero (by exact_mod_cast he.ne') (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _))) l0)
    obtain ⟨p, hp⟩ := iInf_lt_iff.1 (lt_of_le_of_lt (le_of_eq rfl) h2)
    obtain ⟨i, rfl⟩ := sa p
    exact ⟨i, hp.le⟩
  refine ⟨fun m h => (a (Nat.find (ex m h))).1, fun m => ?_, fun m h => ⟨_, Nat.find_spec (ex m h)⟩⟩
  exact (measurable_from_nat (f := fun i => (a i).1)).comp (measurable_find (ex m) fun i => measurableSet_le (plan_meas ht hc _ _) ((listed_meas ht _).const_mul _))

/-- One way, over and over, costs its loss each time. -/
lemma plan_same (hY : 0 < Y) (ht : Measurable top) (u : U) (n : ℕ) : ∀ h, plan B M top (List.replicate n u) 0 h = n * lacks B M top h u := by
  induction n with
  | zero => intro h; simp [plan]
  | succ n ih =>
    intro h
    rw [List.replicate_succ, plan, funext ih, next_mul B M (ENNReal.natCast_ne_top _), lacks_next hY ht]
    push_cast; ring

lemma ahead_up {j m : ℕ} (hj : j ≤ m) (h) : ahead B M top j 0 h ≤ ahead B M top m 0 h := by
  refine monotone_nat_of_le_succ (f := fun d => ahead B M top d 0 h) (fun d => ?_) hj
  have : ∀ d h, ahead B M top d 0 h ≤ ahead B M top (d + 1) 0 h := fun d => by
    induction d with
    | zero => intro h; rw [ahead, zero_mul]; exact zero_le
    | succ d ih => exact fun h => iInf_mono fun u => add_le_add le_rfl (next_mono B M ih h u)
  exact this d h

lemma cert_ahead {m : ℕ} (hm : 0 < m) (h) : cert B M top h ≤ ahead B M top m 0 h := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hm.ne'
  exact iInf_mono fun u => le_self_add
end Agents

section Parabola
variable {H : Type*} [MeasurableSpace H] {Y : ℝ}

/-- One hidden number `v`. The way `u` pays `u v - u² / 4`, and tells `v` in proportion to `u`. The ways are the rationals, so that there are countably many. -/
noncomputable def parabola : Body Unit ℚ Unit 1 where
  p _ _ := 1
  key _ u _ _ := u
  fare u := (u : ℝ) ^ 2 / 4
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey _ _ := measurable_of_countable _
  mfare := measurable_of_countable _

/-- The best pay is a square. -/
def sq (v : Unit → ℝ) : ℝ := v () ^ 2

lemma sq_meas : Measurable sq := (measurable_pi_apply ()).pow_const 2

lemma parabola_lacks (v : Unit → ℝ) (u : ℚ) : sq v - parabola.pay v u = (v () - u / 2) ^ 2 := by
  simp [Body.pay, Body.keys, parabola, dotProduct, sq]; ring

variable (M : Mind Unit H Y)

/-- What isn't known, squared. -/
def wide (h : H) : ℝ := M.C h () ()

/-- What is believed of it. -/
def mid (h : H) : ℝ := M.mean h ()

variable {M}

lemma wide_pos (h : H) : 0 < wide M h := (M.pos h).diag_pos

lemma see (hY : 0 < Y) (h : H) (b : ℝ) : ∫⁻ w, M.bel h w * ENNReal.ofReal ((w () - b) ^ 2) = ENNReal.ofReal ((mid M h - b) ^ 2 + wide M h) := by
  have := M.square hY h (fun _ => 1) b
  simpa [dotProduct, mulVec, wide, mid] using this

lemma lacks_eq (hY : 0 < Y) (h : H) (u : ℚ) : lacks parabola M sq h u = ENNReal.ofReal ((mid M h - u / 2) ^ 2 + wide M h) := by
  rw [← see hY]; simp only [lacks, parabola_lacks]

lemma cert_eq (hY : 0 < Y) (h : H) : cert parabola M sq h = ENNReal.ofReal (wide M h) := by
  have w0 := wide_pos (M := M) h
  refine le_antisymm (ENNReal.le_of_forall_pos_le_add fun ε ε0 _ => ?_) (le_iInf fun u => ?_)
  · have e0 : (0 : ℝ) < ε := by exact_mod_cast ε0
    have s0 : 0 < √(ε : ℝ) := Real.sqrt_pos.2 e0
    obtain ⟨u, h1, h2⟩ := exists_rat_btwn (show 2 * mid M h < 2 * mid M h + 2 * √(ε : ℝ) by linarith)
    refine (iInf_le _ u).trans ?_
    rw [lacks_eq hY, ← ENNReal.ofReal_coe_nnreal, ← ENNReal.ofReal_add w0.le e0.le]
    refine ENNReal.ofReal_le_ofReal ?_
    have := Real.sq_sqrt e0.le
    nlinarith
  · rw [lacks_eq hY]; exact ENNReal.ofReal_le_ofReal (by nlinarith [sq_nonneg (mid M h - u / 2)])

/-- What an episode by `u` leaves, for sure. -/
lemma wide_goes (h h' : H) (u : ℚ) (o) (g : Goes parabola M u o 1 h h') : wide M h' = wide M h - (u * wide M h) ^ 2 / (Y ^ 2 + u ^ 2 * wide M h) := by
  obtain ⟨y, rfl⟩ := g
  have := step_form (v := Y ^ 2) (M.pos h) (fun _ => (u : ℝ)) (fun _ => 1)
  change M.C (M.nx h (fun _ => (u : ℝ)) y) () () = _
  rw [M.C_nx]
  simp only [dotProduct, mulVec, Fintype.sum_unique, PUnit.default_eq_unit, one_mul, mul_one] at this
  rw [this, wide]; congr 2; ring

/-- The mean of the square doesn't change by telling. -/
noncomputable def whole (M : Mind Unit H Y) (h : H) : ℝ≥0∞ := ENNReal.ofReal (mid M h ^ 2 + wide M h)

lemma whole_is (hY : 0 < Y) : whole M = mean M fun w _ => ENNReal.ofReal (w () ^ 2) := funext fun h => by
  have := see (M := M) hY h 0
  simp only [sub_zero] at this
  exact this.symm

lemma whole_meas (hY : 0 < Y) : Measurable (whole M) := by
  rw [whole_is hY]; exact mean_meas M (((measurable_pi_apply ()).comp measurable_fst).pow_const 2).ennreal_ofReal

lemma whole_next (hY : 0 < Y) (h u) : next parabola M (whole M) h u = whole M h := by
  rw [whole_is hY, next_mean _ M hY (((measurable_pi_apply ()).comp measurable_fst).pow_const 2).ennreal_ofReal, after]
  simp only [tell_world hY]
  rw [← sum_mul, chances, one_mul]; rfl

/-- **What any agent loses at the least**, while little can be told: `j` episodes lose what isn't known `j` times, but for a part that grows as `j²`. -/
lemma least_early (hY : 0 < Y) {c : ℝ} (j : ℕ) : 8 * j * (c ^ 2 / Y ^ 2) ≤ 1 → ∀ h, wide M h ≤ c →
    ENNReal.ofReal (j * wide M h) ≤ ahead parabola M sq j 0 h + ENNReal.ofReal (4 * j ^ 2 * (c ^ 2 / Y ^ 2)) * whole M h := by
  have mc := cert_meas_of (B := parabola) (M := M) sq_meas
  induction j with
  | zero => intro _ h _; simp
  | succ j ih =>
    intro hj h hc
    set κ := c ^ 2 / Y ^ 2 with hκ
    have Y2 : 0 < Y ^ 2 := by positivity
    have k0 : 0 ≤ κ := by positivity
    push_cast at hj
    have hj' : 8 * (j : ℝ) * κ ≤ 1 := by nlinarith
    have w0 := wide_pos (M := M) h
    rw [ahead_succ, ENNReal.iInf_add]
    refine le_iInf fun u => ?_
    have h1 : ENNReal.ofReal (j * (wide M h - u ^ 2 * κ)) ≤ next parabola M (ahead parabola M sq j 0) h u + ENNReal.ofReal (4 * j ^ 2 * κ) * whole M h := by
      calc _ = next parabola M (fun _ => ENNReal.ofReal (j * (wide M h - u ^ 2 * κ))) h u := (next_const _ M hY _ h u).symm
        _ ≤ next parabola M (fun h => ahead parabola M sq j 0 h + ENNReal.ofReal (4 * j ^ 2 * κ) * whole M h) h u := next_goes _ M fun o h' g => by
          have e := wide_goes h h' u o g
          have d0 : 0 < Y ^ 2 + (u : ℝ) ^ 2 * wide M h := by positivity
          have q0 : 0 ≤ (u * wide M h) ^ 2 / (Y ^ 2 + u ^ 2 * wide M h) := by positivity
          have q1 : (u * wide M h) ^ 2 / (Y ^ 2 + u ^ 2 * wide M h) ≤ u ^ 2 * κ := by
            rw [hκ, ← mul_div_assoc, mul_pow]
            exact div_le_div₀ (by positivity) (by gcongr) Y2 (le_add_of_nonneg_right (by positivity))
          refine le_trans (ENNReal.ofReal_le_ofReal ?_) (ih hj' h' (by linarith))
          gcongr; linarith
        _ = _ := by rw [next_add _ M (ahead_meas sq_meas (mc.const_mul 0) j), next_mul _ M ENNReal.ofReal_ne_top, whole_next hY]
    have a0 : 0 ≤ (mid M h - u / 2) ^ 2 + wide M h := by positivity
    have b0 : 0 ≤ 8 * j * κ * (mid M h ^ 2 + wide M h) := by positivity
    calc _ ≤ ENNReal.ofReal (((mid M h - u / 2) ^ 2 + wide M h) + (j * (wide M h - u ^ 2 * κ)) + 8 * j * κ * (mid M h ^ 2 + wide M h)) := by
          refine ENNReal.ofReal_le_ofReal ?_
          have a1 : (u : ℝ) ^ 2 ≤ 8 * mid M h ^ 2 + 8 * (mid M h - u / 2) ^ 2 := by nlinarith [sq_nonneg (2 * mid M h + 2 * (mid M h - u / 2))]
          have a2 : j * κ * u ^ 2 ≤ j * κ * (8 * mid M h ^ 2 + 8 * (mid M h - u / 2) ^ 2) := by gcongr
          have a3 : 8 * j * κ * (mid M h - u / 2) ^ 2 ≤ 1 * (mid M h - u / 2) ^ 2 := by gcongr
          have a4 : 0 ≤ 8 * j * κ * wide M h := by positivity
          push_cast; nlinarith
      _ ≤ ENNReal.ofReal ((mid M h - u / 2) ^ 2 + wide M h) + ENNReal.ofReal (j * (wide M h - u ^ 2 * κ)) + ENNReal.ofReal (8 * j * κ * (mid M h ^ 2 + wide M h)) := ENNReal.ofReal_add_le.trans (add_le_add ENNReal.ofReal_add_le le_rfl)
      _ ≤ lacks parabola M sq h u + (next parabola M (ahead parabola M sq j 0) h u + ENNReal.ofReal (4 * j ^ 2 * κ) * whole M h) + ENNReal.ofReal (8 * j * κ) * whole M h := by
          rw [lacks_eq hY, whole, ← ENNReal.ofReal_mul (p := 8 * j * κ) (by positivity)]
          exact add_le_add (add_le_add le_rfl h1) le_rfl
      _ = line parabola M sq j 0 h u + ENNReal.ofReal (4 * j ^ 2 * κ + 8 * j * κ) * whole M h := by
          rw [line, ENNReal.ofReal_add (by positivity) (by positivity)]; ring
      _ ≤ _ := by
          refine add_le_add le_rfl (mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _)
          push_cast; nlinarith

/-- So half of it, as long as `8 j C (μ² + C) ≤ Y²`. -/
lemma least_half (hY : 0 < Y) (j : ℕ) (h : H) (hj : 8 * j * wide M h * (mid M h ^ 2 + wide M h) ≤ Y ^ 2) : ENNReal.ofReal (j * wide M h / 2) ≤ ahead parabola M sq j 0 h := by
  have w0 := wide_pos (M := M) h
  have Y2 : 0 < Y ^ 2 := by positivity
  set C := wide M h with hC
  set q := mid M h ^ 2 + C with hq
  have q0 : 0 < q := by positivity
  have h1 := least_early (M := M) hY (c := C) j (by
    rw [← mul_div_assoc, div_le_one Y2]
    refine le_trans ?_ hj
    have : 0 ≤ 8 * j * C * mid M h ^ 2 := by positivity
    rw [hq]; nlinarith) h le_rfl
  rw [whole, ← hC, ← hq, ← ENNReal.ofReal_mul (by positivity)] at h1
  have h2 : 4 * j ^ 2 * (C ^ 2 / Y ^ 2) * q ≤ j * C / 2 := by
    have e : 4 * j ^ 2 * (C ^ 2 / Y ^ 2) * q = (j * C / 2) * (8 * j * C * q / Y ^ 2) := by field_simp; ring
    rw [e]; exact mul_le_of_le_one_right (by positivity) ((div_le_one Y2).2 hj)
  have h3 := h1.trans (add_le_add le_rfl (ENNReal.ofReal_le_ofReal h2))
  have h4 : ENNReal.ofReal (j * C) = ENNReal.ofReal (j * C / 2) + ENNReal.ofReal (j * C / 2) := by rw [← ENNReal.ofReal_add (by positivity) (by positivity)]; congr 1; ring
  rw [h4] at h3
  exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h3

/-- What one way, over and over, leaves. -/
lemma left_same (hY : 0 < Y) (u : ℚ) (n : ℕ) : ∀ h, left parabola M sq (List.replicate n u) h = ENNReal.ofReal (wide M h * Y ^ 2 / (Y ^ 2 + n * u ^ 2 * wide M h)) := by
  have Y2 : 0 < Y ^ 2 := by positivity
  induction n with
  | zero => intro h; rw [List.replicate_zero, left, cert_eq hY]; congr 1; field_simp; simp
  | succ n ih =>
    intro h
    have w0 := wide_pos (M := M) h
    have e : ∀ o h', Goes parabola M u o 1 h h' → left parabola M sq (List.replicate n u) h' = ENNReal.ofReal (wide M h * Y ^ 2 / (Y ^ 2 + (n + 1 : ℕ) * u ^ 2 * wide M h)) := fun o h' g => by
      rw [ih, wide_goes h h' u o g]; congr 1
      set C := wide M h
      have d0 : 0 < Y ^ 2 + (u : ℝ) ^ 2 * C := by positivity
      have e1 : C - (u * C) ^ 2 / (Y ^ 2 + u ^ 2 * C) = C * Y ^ 2 / (Y ^ 2 + u ^ 2 * C) := by field_simp; ring
      rw [e1]
      have d1 : 0 < Y ^ 2 + (n + 1 : ℕ) * (u : ℝ) ^ 2 * C := by positivity
      have d2 : 0 < Y ^ 2 + n * (u : ℝ) ^ 2 * (C * Y ^ 2 / (Y ^ 2 + u ^ 2 * C)) := by positivity
      rw [div_eq_div_iff d2.ne' d1.ne']
      field_simp; push_cast; ring
    rw [List.replicate_succ, left]
    exact le_antisymm ((next_goes _ M fun o h' g => (e o h' g).le).trans (next_const _ M hY _ h _).le) ((next_const _ M hY _ h _).ge.trans (next_goes _ M fun o h' g => (e o h' g).ge))

/-- **A body that shares.** From every belief: the empty list, or one way over and over, about `Y² D / (4 C (μ² + C))` times. `R` hangs on `δ = 1 / D` alone: not on the belief, the noise, or the length. -/
theorem parabola_shares (hY : 0 < Y) (M : Mind Unit H Y) {D : ℕ} (hD : 0 < D) (S : ℕ) : Shares parabola M sq (D : ℝ≥0∞)⁻¹ (18 * D + 3 : ℕ) S := by
  refine shares_of sq_meas (cert_meas_of sq_meas) fun m hm _ h => ?_
  have w0 := wide_pos (M := M) h
  have Y2 : 0 < Y ^ 2 := by positivity
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  obtain ⟨C, hC⟩ : ∃ C, C = wide M h := ⟨_, rfl⟩
  obtain ⟨μ, hμ⟩ : ∃ μ, μ = mid M h := ⟨_, rfl⟩
  obtain ⟨q, hq⟩ : ∃ q, q = μ ^ 2 + C := ⟨_, rfl⟩
  have C0 : 0 < C := hC ▸ w0
  have q0 : 0 < q := by rw [hq]; positivity
  have half := fun j => least_half (M := M) hY j h
  rw [← hC, ← hμ, ← hq] at half
  by_cases hs : 8 * m * C * q ≤ Y ^ 2
  · right
    have h1 := half m hs
    rw [cert_eq hY, ← hC, ← ENNReal.ofReal_natCast m, ← ENNReal.ofReal_mul (Nat.cast_nonneg m)]
    calc _ = 2 * ENNReal.ofReal (m * C / 2) := by rw [← ENNReal.ofReal_ofNat, ← ENNReal.ofReal_mul (by norm_num)]; congr 1; ring
      _ ≤ _ := mul_le_mul' (by exact_mod_cast (by omega : 2 ≤ 18 * D + 3)) h1
  · left
    rw [not_le] at hs
    -- the best agent loses `t C / 24` at the least, `t = Y² / (C q)`
    obtain ⟨t, ht⟩ : ∃ t, t = Y ^ 2 / (C * q) := ⟨_, rfl⟩
    have t0 : 0 < t := by rw [ht]; positivity
    have tq : t * (C * q) = Y ^ 2 := by rw [ht]; field_simp
    have low1 : ENNReal.ofReal C ≤ ahead parabola M sq m 0 h := by rw [hC, ← cert_eq hY]; exact cert_ahead hm h
    have low : ENNReal.ofReal (t * C / 24) ≤ ahead parabola M sq m 0 h := by
      set j := ⌊t / 8⌋₊ with hj
      have j1 : (j : ℝ) ≤ t / 8 := Nat.floor_le (by positivity)
      have j2 : t / 8 < j + 1 := Nat.lt_floor_add_one _
      have jm : j ≤ m := by
        have : (j : ℝ) < m := by
          refine lt_of_le_of_lt j1 ?_
          by_contra k
          rw [not_lt] at k
          have : m * (C * q) ≤ t / 8 * (C * q) := by gcongr
          nlinarith
        exact_mod_cast this.le
      have h1 := (half j (by have : j * (C * q) ≤ t / 8 * (C * q) := by gcongr
                             nlinarith)).trans (ahead_up jm h)
      rcases Nat.lt_or_ge j 2 with k | k
      · refine le_trans (ENNReal.ofReal_le_ofReal ?_) low1
        have : (j : ℝ) ≤ 1 := by exact_mod_cast (by omega : j ≤ 1)
        nlinarith
      · refine le_trans (ENNReal.ofReal_le_ofReal ?_) h1
        have : (2 : ℝ) ≤ j := by exact_mod_cast k
        nlinarith
    -- a way that lies outward, half as far again as what isn't known
    obtain ⟨u, u1, u2⟩ : ∃ u : ℚ, q ≤ (u / 2 : ℝ) ^ 2 ∧ (μ - u / 2) ^ 2 ≤ 2 * C := by
      have s0 : 0 < √C := Real.sqrt_pos.2 C0
      have s1 := Real.sq_sqrt C0.le
      rcases le_total 0 μ with p | p
      · obtain ⟨u, a, b⟩ := exists_rat_btwn (show 2 * (μ + √C) < 2 * (μ + 5 / 4 * √C) by linarith)
        refine ⟨u, ?_, by nlinarith⟩
        have : (μ + √C) ^ 2 ≤ (u / 2 : ℝ) ^ 2 := by gcongr; linarith
        rw [hq]; nlinarith [mul_nonneg p s0.le]
      · obtain ⟨u, a, b⟩ := exists_rat_btwn (show 2 * (μ - 5 / 4 * √C) < 2 * (μ - √C) by linarith)
        refine ⟨u, ?_, by nlinarith⟩
        have : (-μ + √C) ^ 2 ≤ (-(u / 2) : ℝ) ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
        rw [neg_sq] at this
        rw [hq]; nlinarith [mul_nonneg (neg_nonneg.2 p) s0.le]
    obtain ⟨n, hn⟩ : ∃ n : ℕ, n = ⌈t * D / 4⌉₊ := ⟨_, rfl⟩
    have n1 : t * D / 4 ≤ n := hn ▸ Nat.le_ceil _
    have n2 : (n : ℝ) < t * D / 4 + 1 := hn ▸ Nat.ceil_lt_add_one (by positivity)
    refine ⟨List.replicate n u, ?_, ?_⟩
    · rw [left_same hY, cert_eq hY, ← hC, ← ENNReal.ofReal_natCast D, ← ENNReal.ofReal_inv_of_pos D0, ← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      rw [div_le_iff₀ (by positivity)]
      have a1 : t * D / 4 * (4 * q) * C ≤ n * u ^ 2 * C := by gcongr; linarith
      have a2 : t * D / 4 * (4 * q) * C = D * Y ^ 2 := by rw [← tq]; ring
      calc C * Y ^ 2 = (D : ℝ)⁻¹ * C * (D * Y ^ 2) := by field_simp
        _ ≤ _ := by gcongr; linarith
    · rw [plan_same hY sq_meas, lacks_eq hY, ← hC, ← hμ]
      calc _ ≤ ENNReal.ofReal (t * D / 4 + 1) * ENNReal.ofReal (3 * C) := by
            rw [← ENNReal.ofReal_natCast n]
            exact mul_le_mul' (ENNReal.ofReal_le_ofReal n2.le) (ENNReal.ofReal_le_ofReal (by linarith))
        _ = (18 * D : ℕ) * ENNReal.ofReal (t * C / 24) + 3 * ENNReal.ofReal C := by
            rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _), show (3 : ℝ≥0∞) = ENNReal.ofReal 3 by simp, ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by positivity) (by positivity)]
            congr 1; push_cast; ring
        _ ≤ (18 * D : ℕ) * ahead parabola M sq m 0 h + 3 * ahead parabola M sq m 0 h := add_le_add (mul_le_mul_right low _) (mul_le_mul_right low1 _)
        _ = _ := by push_cast; ring

/-- **So lists chosen anew are near the best there**: such an agent there is, and it is within a constant times `log₂ N + 3` of any, `N` untold. -/
theorem parabola_near (hY : 0 < Y) (M : Mind Unit H Y) : ∃ act : ℕ → H → ℚ, (∀ m, Measurable (act m)) ∧ Lives parabola M sq 1 act ∧
    ∀ (N : ℕ), 0 < N → ∀ σ' : ℕ → H → ℚ, (∀ n, Measurable (σ' n)) → ∀ h,
      ∫⁻ w, M.bel h w * parabola.lose M sq (run act N) N w h ≤ 83016 * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * parabola.lose M sq σ' N w h := by
  have hc := cert_meas_of (B := parabola) (M := M) sq_meas
  obtain ⟨act, ha, hl⟩ := there_is_one_of_many (B := parabola) (M := M) (top := sq) sq_meas (e := 1) one_pos (fun h => by rw [cert_eq hY]; exact (ENNReal.ofReal_pos.2 (wide_pos h)).ne') fun X h => by
    refine ne_top_of_le_ne_top ?_ ((listed_any hY sq_meas (ENNReal.natCast_ne_top X) [] h))
    rw [plan, cert_eq hY]; finiteness
  refine ⟨act, ha, hl, fun N hN σ' hσ h => ?_⟩
  refine (lists_near (e := 1) (δ := ((192 : ℕ) : ℝ≥0∞)⁻¹) (R := (18 * 192 + 3 : ℕ)) hY sq_meas hc (fun X => listed_meas sq_meas X) (fun d => ahead_meas sq_meas (hc.const_mul 0) d) ha (ENNReal.natCast_ne_top _) (by norm_num) ?_ hl hN (parabola_shares hY M (by norm_num) _) hσ h).trans (le_of_eq ?_)
  · rw [ENNReal.coe_one, show (96 : ℝ≥0∞) * (1 + 1) = ((192 : ℕ) : ℝ≥0∞) by norm_num, ENNReal.mul_inv_cancel (by norm_num) (by norm_num)]
  · rw [ENNReal.coe_one, show (12 : ℝ≥0∞) * (1 + 1) * ((18 * 192 + 3 : ℕ) : ℝ≥0∞) = 83016 by norm_num]
end Parabola

/-! ### The hint isn't asked for, whatever the end of the list -/

section Hint
variable {H : Type*} [MeasurableSpace H] {Y T c : ℝ} {M : Mind Bool H Y}

/-- **Not for ties, nor for want of `N`.** With any `x ≥ 1` episodes by the mean at the end of the lists, and any slack `e / x`, no list that begins with the hint is near the least, if the hint costs more than `2 e v` and small terms (`v` is what isn't known at the start). So one told `N`, with `x` the episodes it has left, doesn't ask either. -/
theorem not_asked (hY : 0 < Y) (hc : 0 ≤ c) (hT : 1 ≤ T) {e : ℝ≥0} {v : ℝ} (hv0 : 0 ≤ v) (hv : hoped T = ENNReal.ofReal v) {x : ℝ} (x1 : 1 ≤ x)
    (h1 : 2 * e * v + x * Real.exp (-(T ^ 2 / 2)) < c) (h2 : 2 * e * v + (x + e) * Y < c) {h : H} (s : Shy M h) (l : List Way) :
    (1 + e * (ENNReal.ofReal x)⁻¹) * listed (hint T c) M (goes T) (ENNReal.ofReal x) h < plan (hint T c) M (goes T) (.ask :: l) (ENNReal.ofReal x) h := by
  by_contra hl
  rw [not_lt] at hl
  have T0 : 0 ≤ T := by linarith
  have ht := goes_meas (T := T)
  have hc' := cert_meas_of (B := hint T c) (M := M) ht
  have x0 : 0 < x := by linarith
  have e0 : (0 : ℝ) ≤ e := e.2
  have Xt : ENNReal.ofReal x ≠ ⊤ := ENNReal.ofReal_ne_top
  have sl : 1 + (e : ℝ≥0∞) * (ENNReal.ofReal x)⁻¹ = ENNReal.ofReal (1 + e / x) := by
    rw [ENNReal.ofReal_add zero_le_one (by positivity), ENNReal.ofReal_one, div_eq_mul_inv, ENNReal.ofReal_mul e0, ENNReal.ofReal_inv_of_pos x0, ENNReal.ofReal_coe_nnreal]
  have up : ∀ (u : Way) {b : ℝ}, 0 ≤ b → plan (hint T c) M (goes T) [u] (ENNReal.ofReal x) h ≤ ENNReal.ofReal b → plan (hint T c) M (goes T) (.ask :: l) (ENNReal.ofReal x) h ≤ ENNReal.ofReal ((1 + e / x) * b) := fun u b b0 k => by
    rw [ENNReal.ofReal_mul (by positivity)]
    exact hl.trans (mul_le_mul' sl.le ((listed_le _ h u []).trans k))
  have ps : plan (hint T c) M (goes T) [.stay] (ENNReal.ofReal x) h ≤ ENNReal.ofReal (v + x * v) := by
    rw [plan, shy_stay s, ENNReal.ofReal_add hv0 (by positivity), ENNReal.ofReal_mul x0.le, ← hv, ← shy_cert hY hc T0 s]
    exact add_le_add le_rfl ((next_mul _ M Xt h _).le.trans (mul_le_mul_right (cert_next hY ht h _) _))
  have pg : plan (hint T c) M (goes T) [.go] (ENNReal.ofReal x) h ≤ ENNReal.ofReal (v + T + x * Y) := by
    rw [plan, shy_go hY hc T0 s, ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_add hv0 T0, ← hv, ENNReal.ofReal_mul x0.le]
    refine add_le_add le_rfl ((next_goes _ M (g := fun _ => ENNReal.ofReal x * ENNReal.ofReal Y) fun o h' g => ?_).trans (next_const _ M hY _ h _).le)
    exact mul_le_mul_right (cert_known hY hc h' hY (go_tells hY g)) _
  have as : lacks (hint T c) M (goes T) h .ask = ENNReal.ofReal (v + c) := by rw [ask_lacks hc, shy_stay s, ENNReal.ofReal_add hv0 hc, hv]
  have ix : e / x * x = e := by field_simp
  have ix1 : e / x ≤ e := div_le_self e0 x1
  have ix0 : 0 ≤ e / x := by positivity
  have u1 := up .stay (by positivity) ps
  have u2 := up .go (by positivity) pg
  have a3 : e / x * v ≤ e * v := by gcongr
  by_cases hg : Way.go ∈ l
  · have lo : ENNReal.ofReal (v + c + (v + T)) ≤ plan (hint T c) M (goes T) (.ask :: l) (ENNReal.ofReal x) h := by
      rw [plan, as, ENNReal.ofReal_add (p := v + c) (by positivity) (by positivity), ENNReal.ofReal_add hv0 T0, ← hv, ← shy_go hY hc T0 s, ← lacks_next (B := hint T c) (M := M) hY ht h .go .ask]
      exact add_le_add le_rfl (next_mono _ M (pays hY ht l hg) h _)
    have w1 := (ENNReal.ofReal_le_ofReal_iff (by positivity)).1 (lo.trans u1)
    have w2 := (ENNReal.ofReal_le_ofReal_iff (by positivity)).1 (lo.trans u2)
    have a1 : (1 + e / x) * (v + x * v) = v + e / x * v + x * v + (e / x * x) * v := by ring
    have a2 : (1 + e / x) * (v + T + x * Y) = v + T + x * Y + e / x * v + e / x * T + (e / x * x) * Y := by ring
    rw [a1, ix] at w1; rw [a2, ix] at w2
    have xY : 0 ≤ (x + e) * Y := by positivity
    rcases le_total (x * v) T with k | k
    · linarith
    · have a4 : e / x * T ≤ e * v := by
        calc _ ≤ e / x * (x * v) := by gcongr
          _ = e * v := by rw [← mul_assoc, ix]
      linarith
  · have hg' : ∀ u ∈ l, u ≠ Way.go := fun u hu k => hg (k ▸ hu)
    have lo : ENNReal.ofReal (v + c + x * v) ≤ plan (hint T c) M (goes T) (.ask :: l) (ENNReal.ofReal x) h + ENNReal.ofReal (x * Real.exp (-(T ^ 2 / 2))) := by
      rw [plan, as, ENNReal.ofReal_add (p := v + c) (by positivity) (by positivity), add_assoc, ENNReal.ofReal_mul x0.le, ENNReal.ofReal_mul x0.le, ← hv, ← shy_alone s, ← shy_stay (c := c) s]
      refine add_le_add le_rfl ?_
      calc _ = next (hint T c) M (fun h => ENNReal.ofReal x * lacks (hint T c) M (goes T) h .stay) h .ask := by rw [next_mul _ M Xt, lacks_next hY ht]
        _ ≤ next (hint T c) M (fun h => plan (hint T c) M (goes T) l (ENNReal.ofReal x) h + ENNReal.ofReal x * alone M T h) h .ask := next_goes _ M fun o h' g => no_go hY hc hT Xt l hg' h' (apart_goes (by decide) _ _ _ g s.apart)
        _ = _ := by rw [next_add _ M (plan_meas ht hc' l _), next_mul _ M Xt, alone_next hY]
    have w := lo.trans (add_le_add u1 le_rfl)
    rw [← ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_le_ofReal_iff (by positivity)] at w
    have a1 : (1 + e / x) * (v + x * v) = v + e / x * v + x * v + (e / x * x) * v := by ring
    rw [a1, ix] at w
    linarith
end Hint

end Checks
end Lists
end Bamdp

#print axioms Bamdp.Lists.Checks.near_by_class
#print axioms Bamdp.Lists.Checks.class_of
#print axioms Bamdp.Lists.Checks.lists_near
#print axioms Bamdp.Lists.Checks.tree_class
#print axioms Bamdp.Lists.Checks.there_is_one_of_many
#print axioms Bamdp.Lists.Checks.least_early
#print axioms Bamdp.Lists.Checks.parabola_shares
#print axioms Bamdp.Lists.Checks.parabola_near
#print axioms Bamdp.Lists.Checks.not_asked

