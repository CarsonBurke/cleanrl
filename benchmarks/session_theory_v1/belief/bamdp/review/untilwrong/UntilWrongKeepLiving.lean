import BamdpKeepLiving
import UntilWrongPriced

/-!
# A reading of `BamdpKeepLiving`

**Another body.** `chain_any`: a chain of places, more of them an episode than `v` has directions, whatever the walk from place to place costs (`lo` to `hi` a place). The agent of `rolling` is within `1 + 15 √(hi / lo)` times of any agent, from any width of belief even in all directions, with nothing beside. `chain_ways`: all that `Ways` asks is met. `walk_costs`: `hi / lo` for a walk, whatever its length. No kicks there; `chain_floor` allows them in the directions it doesn't count.

**The floor.** `floor_any`: `limbs_floor` for any body in episodes, with chance in the course, and where living shows up to `φ` an episode. An agent is a way chosen at each record and held through the episode.

**`shown`.** `shown_ge`: it is no log while `N f ≤ p`, but goes with `N`. `within_a_log`: from a belief even in every direction it can go for a factor, `17 + 15 κ (1 + log N)`, with nothing beside.

**`own_price`.** `held_too_long`: with `j` held fixed, a way that beats the mean by its own price can lose more than the same way held for fewer episodes. `list_price`: the price of ONE episode is every fall after it, at what the plan will have told by then, with no `j` in it. A plan each episode of which is best by that is best among all lists of ways (`plan_course`, sure telling).
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace KeepLiving
namespace Checks
open Gaussian PricedEpisodes
open PricedEpisodes.Checks (chain shape bend summit chain_loss bend_pos)

/-! ### A floor for any body in episodes -/

section Any
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N : ℕ} {Y A b r φ p : ℝ} {J : Finset k} {top : (k → ℝ) → ℝ} {σ : ℕ → H → U}

/-- An episode costs `b` times the doubt at least, if its pay falls off so about some place. -/
lemma first_any (B : Body k U O L) (M : Mind k H Y) (hY : 0 < Y) (hb : 0 ≤ b) {u : U} (x : k → ℝ) (hx : ∀ v, b * ∑ j, (v j - x j) ^ 2 ≤ top v - B.pay v u) (h : H) :
    ENNReal.ofReal (b * ∑ j, M.C h j j) ≤ lacks B M top h u := by
  have c0 : ∀ j, 0 ≤ M.C h j j := fun j => by have := form_nonneg (M.pos h) (Pi.single j 1); simpa using this
  have one : ∀ j, ∫⁻ w, M.bel h w * ENNReal.ofReal ((w j - x j) ^ 2) = ENNReal.ofReal ((M.mean h j - x j) ^ 2 + M.C h j j) := fun j => by
    have := M.square hY h (Pi.single j 1) (x j); simpa using this
  have mq : ∀ j, Measurable fun w : k → ℝ => M.bel h w * ENNReal.ofReal ((w j - x j) ^ 2) := fun j => by
    have m1 : Measurable fun w : k → ℝ => (w j - x j) ^ 2 := by fun_prop
    exact (M.bel_meas h).mul m1.ennreal_ofReal
  calc _ ≤ ENNReal.ofReal b * ∑ j, ENNReal.ofReal ((M.mean h j - x j) ^ 2 + M.C h j j) := by
        rw [ENNReal.ofReal_mul hb, ENNReal.ofReal_sum_of_nonneg fun j _ => c0 j]
        exact mul_le_mul_right (sum_le_sum fun j _ => ENNReal.ofReal_le_ofReal (by linarith [sq_nonneg (M.mean h j - x j)])) _
    _ = ∫⁻ w, ENNReal.ofReal b * ∑ j, M.bel h w * ENNReal.ofReal ((w j - x j) ^ 2) := by
        rw [lintegral_const_mul _ (Finset.measurable_sum _ fun j _ => mq j), lintegral_finsetSum _ fun j _ => mq j]; simp only [one]
    _ ≤ _ := lintegral_mono fun w => by
        rw [← mul_sum, mul_left_comm, ← ENNReal.ofReal_sum_of_nonneg fun j _ => sq_nonneg _, ← ENNReal.ofReal_mul hb]
        exact mul_le_mul_right (ENNReal.ofReal_le_ofReal (hx w)) _

lemma known_at (M : Mind k H Y) (h : H) : Measurable fun w : k → ℝ => beside_known J w (M.C h)⁻¹ := by
  have g : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have m := (beside_meas (J := J) M).comp g
  simpa only [Function.comp_def] using m

lemma short_meas (B : Body k U O L) (mt : Measurable top) (u : U) : Measurable fun w => top w - B.pay w u := by
  have m1 : Measurable fun w : k → ℝ => B.keys u ⬝ᵥ w := meas_dot measurable_const measurable_id
  exact mt.sub (m1.sub_const _)

/-- `KeepLiving.owed` for any body. `r`: what an episode off the best places tells beside `v`, by what it loses. `φ`: what comes anyhow. -/
lemma owed_any (B : Body k U O L) (M : Mind k H Y) (hY : 0 < Y) (hA : 0 < A) (hb : 0 ≤ b) (hr : 0 ≤ r) (hφ : 0 ≤ φ) (mt : Measurable top) (up : ∀ v u, B.pay v u ≤ top v)
    (first : ∀ h u, ENNReal.ofReal (b * ∑ j, M.C h j j) ≤ lacks B M top h u)
    (tells : ∀ w u o, ∑ j ∈ J, beside J w j ⬝ᵥ B.told Y L u o *ᵥ beside J w j ≤ r / Y ^ 2 * (top w - B.pay w u) + φ * J.card) (hσ : ∀ n, Measurable (σ n)) (n) (hn : n ≤ N) : ∀ h,
    ENNReal.ofReal (n * (b * (2 * ((J.card : ℝ) - 1) / A))) ≤ ∫⁻ w, M.bel h w * (ENNReal.ofReal (1 + b * r * N / (Y ^ 2 * A ^ 2)) * B.lose M top σ n w h + ENNReal.ofReal (n * (b * ((beside_known J w (M.C h)⁻¹ + n * (φ * J.card)) / A ^ 2)))) := by
  induction n with
  | zero => intro h; simp
  | succ n ih =>
    intro h
    have hn' : (n : ℝ) ≤ N := by exact_mod_cast (by omega : n ≤ N)
    set μ := ENNReal.ofReal (1 + b * r * N / (Y ^ 2 * A ^ 2)) with hμ
    set u := σ n h with hu
    set l : (k → ℝ) → ℝ := fun w => top w - B.pay w u with hl
    have l0 : ∀ w, 0 ≤ l w := fun w => sub_nonneg.2 (up w u)
    set K : (k → ℝ) → ℝ := fun w => beside_known J w (M.C h)⁻¹ with hK
    have k0 : ∀ w, 0 ≤ K w := fun w => sum_nonneg fun j _ => form_nonneg (M.pos h).inv _
    set Φ := φ * J.card with hΦ
    have Φ0 : 0 ≤ Φ := by positivity
    set c : (k → ℝ) → ℝ≥0∞ := fun w => ENNReal.ofReal (n * (b * ((K w + (r / Y ^ 2 * l w + Φ) + n * Φ) / A ^ 2))) with hc
    have ml := B.lose_meas M mt hσ n
    have mκ := beside_meas (J := J) M
    have me : Measurable l := short_meas B mt u
    have mK : Measurable K := known_at M h
    have b' := M.bel_meas h
    have mg : Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (n * (b * ((beside_known J p.1 (M.C p.2)⁻¹ + n * Φ) / A ^ 2))) := by
      have m1 := ((((mκ.add_const (n * Φ)).div_const (A ^ 2)).const_mul b).const_mul (n : ℝ))
      exact m1.ennreal_ofReal
    have mc : Measurable c := by
      have m1 := (((((mK.add ((me.const_mul (r / Y ^ 2)).add_const Φ)).add_const (n * Φ)).div_const (A ^ 2)).const_mul b).const_mul (n : ℝ))
      exact m1.ennreal_ofReal
    have mT : ∀ o, Measurable fun w => B.tell M (B.lose M top σ n) u o L w h := fun o => (B.tell_at M ml u o L).comp (measurable_id.prodMk measurable_const)
    set X := ENNReal.ofReal (n * (b * (2 * ((J.card : ℝ) - 1) / A))) with hX
    have s1 : ∀ o, X ≤ ∫⁻ w, M.bel h w * (μ * B.tell M (B.lose M top σ n) u o L w h + c w) := fun o => by
      have h1 := B.onward_ge M hY (f := fun w h => μ * B.lose M top σ n w h + ENNReal.ofReal (n * (b * ((beside_known J w (M.C h)⁻¹ + n * Φ) / A ^ 2)))) ((ml.const_mul _).add mg) u o L h fun h' _ => ih (by omega) h'
      refine h1.trans (lintegral_mono fun w => mul_le_mul_right ?_ _)
      have e : ∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y L u o → beside_known J w (M.C h')⁻¹ = K w + ∑ j ∈ J, beside J w j ⬝ᵥ B.told Y L u o *ᵥ beside J w j := fun h' e => by
        simp only [hK, beside_known, e, add_mulVec, dotProduct_add, sum_add_distrib]
      rw [tell_known B M (f := fun w h => μ * B.lose M top σ n w h) (g := fun w h => ENNReal.ofReal (n * (b * ((beside_known J w (M.C h)⁻¹ + n * Φ) / A ^ 2)))) hY u o L w h _ fun h' he => by rw [e h' he], B.tell_mul M ml]
      refine add_le_add le_rfl (ENNReal.ofReal_le_ofReal ?_)
      have := tells w u o
      gcongr
    have s1' : X ≤ ∫⁻ w, M.bel h w * (μ * ∑ o, ENNReal.ofReal (B.p u o) * B.tell M (B.lose M top σ n) u o L w h + c w) := by
      have m1 : ∀ o, Measurable fun w => M.bel h w * (μ * B.tell M (B.lose M top σ n) u o L w h + c w) := fun o => b'.mul (((mT o).const_mul _).add mc)
      calc X = ∑ o, ENNReal.ofReal (B.p u o) * X := by rw [← sum_mul, chances, one_mul]
        _ ≤ ∑ o, ENNReal.ofReal (B.p u o) * ∫⁻ w, M.bel h w * (μ * B.tell M (B.lose M top σ n) u o L w h + c w) := sum_le_sum fun o _ => mul_le_mul_right (s1 o) _
        _ = ∫⁻ w, ∑ o, ENNReal.ofReal (B.p u o) * (M.bel h w * (μ * B.tell M (B.lose M top σ n) u o L w h + c w)) := by
            rw [lintegral_finsetSum _ fun o _ => (m1 o).const_mul _]; exact Finset.sum_congr rfl fun o _ => (lintegral_const_mul _ (m1 o)).symm
        _ = _ := lintegral_congr fun w => by
            have h1 : ∑ o, ENNReal.ofReal (B.p u o) * c w = c w := by rw [← sum_mul, chances, one_mul]
            calc _ = M.bel h w * (μ * ∑ o, ENNReal.ofReal (B.p u o) * B.tell M (B.lose M top σ n) u o L w h + ∑ o, ENNReal.ofReal (B.p u o) * c w) := by
                  rw [mul_sum, ← sum_add_distrib, mul_sum]; exact Finset.sum_congr rfl fun o _ => by ring
              _ = _ := by rw [h1]
    have s2 : ENNReal.ofReal (b * (2 * ((J.card : ℝ) - 1) / A)) ≤ ∫⁻ w, M.bel h w * (ENNReal.ofReal (l w) + ENNReal.ofReal (b * (K w / A ^ 2))) := by
      have be : Measurable fun w => M.bel h w * ENNReal.ofReal (l w) := b'.mul me.ennreal_ofReal
      simp only [mul_add]
      rw [lintegral_add_left be]
      refine le_trans ?_ (add_le_add (first h u) le_rfl)
      calc _ = ∫⁻ w, M.bel h w * ENNReal.ofReal (b * (2 * ((J.card : ℝ) - 1) / A)) := by rw [lintegral_mul_const _ b', M.bel_one, one_mul]
        _ ≤ ∫⁻ w, (M.bel h w * ENNReal.ofReal (b * ∑ j, M.C h j j) + M.bel h w * ENNReal.ofReal (b * (K w / A ^ 2))) := lintegral_mono fun w => by
          rw [← mul_add]
          refine mul_le_mul_right ((ENNReal.ofReal_le_ofReal ?_).trans ENNReal.ofReal_add_le) _
          rw [← mul_add]; exact mul_le_mul_of_nonneg_left (doubt_low M hA h w) hb
        _ = _ := by rw [lintegral_add_left (b'.mul_const _), lintegral_mul_const _ b', M.bel_one, one_mul]
    have mB : Measurable fun w : k → ℝ => M.bel h w * (ENNReal.ofReal (l w) + ENNReal.ofReal (b * (K w / A ^ 2))) :=
      b'.mul (me.ennreal_ofReal.add ((mK.div_const _).const_mul _).ennreal_ofReal)
    have e : ((n + 1 : ℕ) : ℝ) * (b * (2 * ((J.card : ℝ) - 1) / A)) = n * (b * (2 * ((J.card : ℝ) - 1) / A)) + b * (2 * ((J.card : ℝ) - 1) / A) := by push_cast; ring
    rw [e]
    refine (ENNReal.ofReal_add_le.trans (add_le_add s1' s2)).trans ?_
    rw [← lintegral_add_right _ mB]
    refine lintegral_mono fun w => ?_
    rw [← mul_add]
    refine mul_le_mul_right ?_ _
    have hL : B.lose M top σ (n + 1) w h = ENNReal.ofReal (l w) + ∑ o, ENNReal.ofReal (B.p u o) * B.tell M (B.lose M top σ n) u o L w h := rfl
    rw [hL, mul_add]
    set Z := μ * ∑ o, ENNReal.ofReal (B.p u o) * B.tell M (B.lose M top σ n) u o L w h
    have k1 := k0 w
    have l1 := l0 w
    have goal : c w + (ENNReal.ofReal (l w) + ENNReal.ofReal (b * (K w / A ^ 2))) ≤ μ * ENNReal.ofReal (l w) + ENNReal.ofReal (((n + 1 : ℕ) : ℝ) * (b * ((K w + ((n + 1 : ℕ) : ℝ) * Φ) / A ^ 2))) := by
      rw [hμ, hc, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add l1 (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      set s := 1 / (Y ^ 2 * A ^ 2) with hs
      have s0 : 0 < s := by positivity
      have g1 : n * (b * ((K w + (r / Y ^ 2 * l w + Φ) + n * Φ) / A ^ 2)) = n * (b * ((K w + (n + 1) * Φ) / A ^ 2)) + n * (b * r * s * l w) := by rw [hs]; field_simp; ring
      have g2 : b * r * N / (Y ^ 2 * A ^ 2) = N * (b * r * s) := by rw [hs]; ring
      have g3 : n * (b * r * s * l w) ≤ N * (b * r * s * l w) := mul_le_mul_of_nonneg_right hn' (by positivity)
      have g4 : 0 ≤ b * (((n + 1) * Φ) / A ^ 2) := by positivity
      have g5 : b * ((K w + (n + 1) * Φ) / A ^ 2) = b * (K w / A ^ 2) + b * (((n + 1) * Φ) / A ^ 2) := by ring
      rw [g1, g2]; push_cast; linarith
    calc _ = Z + (c w + (ENNReal.ofReal (l w) + ENNReal.ofReal (b * (K w / A ^ 2)))) := by rw [add_assoc]
      _ ≤ Z + _ := add_le_add le_rfl goal
      _ = _ := by simp only [hK]; ring

/-- **A floor for any agent, in any body in episodes**, with chance in the course or not: an episode costs `b` times the doubt at the least, off the best places it tells `r / Y²` of what it loses, and `φ` a direction comes anyhow. `m`: any bound on `√(b r N) / Y` and on all that is known at the start or comes anyhow. -/
theorem floor_any (B : Body k U O L) (M : Mind k H Y) (hY : 0 < Y) (hb : 0 ≤ b) (hr : 0 ≤ r) (hφ : 0 ≤ φ) (mt : Measurable top) (up : ∀ v u, B.pay v u ≤ top v)
    (first : ∀ h u, ENNReal.ofReal (b * ∑ j, M.C h j j) ≤ lacks B M top h u)
    (tells : ∀ w u o, ∑ j ∈ J, beside J w j ⬝ᵥ B.told Y L u o *ᵥ beside J w j ≤ r / Y ^ 2 * (top w - B.pay w u) + φ * J.card) (hσ : ∀ n, Measurable (σ n)) (hJ : 2 ≤ J.card) (hp : 0 ≤ p) {h : H}
    (hk : ∀ y : k → ℝ, (∀ j ∉ J, y j = 0) → y ⬝ᵥ (M.C h)⁻¹ *ᵥ y ≤ p * (y ⬝ᵥ y)) {m : ℝ} (hm : 0 < m) (h1 : b * r * N ≤ (Y * m) ^ 2) (h2 : p + N * φ ≤ m) :
    ENNReal.ofReal (2 / 5 * ((J.card : ℝ) - 1) * (b * N / m)) ≤ ∫⁻ w, M.bel h w * B.lose M top σ N w h := by
  have hJ' : (2 : ℝ) ≤ J.card := by exact_mod_cast hJ
  have h3 := owed_any (N := N) (σ := σ) (J := J) B M hY (show 0 < 2 * m by positivity) hb hr hφ mt up first tells hσ N le_rfl h
  set V := ∫⁻ w, M.bel h w * B.lose M top σ N w h with hV
  have b' := M.bel_meas h
  have ml : Measurable fun w => M.bel h w * B.lose M top σ N w h := b'.mul ((B.lose_meas M mt hσ N).comp (measurable_id.prodMk measurable_const))
  have hK : ∀ w, beside_known J w (M.C h)⁻¹ ≤ p * J.card := fun w => by
    rw [beside_known, mul_comm, ← nsmul_eq_mul]
    refine sum_le_card_nsmul _ _ _ fun j hj => (hk _ fun i hi => by simp [beside, hi]).trans ?_
    obtain ⟨e1, e2⟩ := beside_norm (J := J) w hj
    rw [e1, e2]
    have : 0 ≤ w j ^ 2 / ∑ i ∈ J, w i ^ 2 := div_nonneg (sq_nonneg _) (sum_nonneg fun _ _ => sq_nonneg _)
    nlinarith
  have hμ : 1 + b * r * N / (Y ^ 2 * (2 * m) ^ 2) ≤ 5 / 4 := by
    have : b * r * N / (Y ^ 2 * (2 * m) ^ 2) ≤ 1 / 4 := by rw [div_le_iff₀ (by positivity)]; nlinarith
    linarith
  set z := N * (b * (((J.card : ℝ) - 1) / (2 * m))) with hz
  have z0 : 0 ≤ z := by have : 0 ≤ (J.card : ℝ) - 1 := by linarith
                        positivity
  have h4 : ENNReal.ofReal (2 * z) ≤ ENNReal.ofReal (5 / 4) * V + ENNReal.ofReal z := by
    have e1 : N * (b * (2 * ((J.card : ℝ) - 1) / (2 * m))) = 2 * z := by rw [hz]; ring
    rw [e1] at h3
    refine h3.trans ?_
    calc _ ≤ ∫⁻ w, (ENNReal.ofReal (5 / 4) * (M.bel h w * B.lose M top σ N w h) + M.bel h w * ENNReal.ofReal z) := lintegral_mono fun w => by
          rw [mul_add, mul_left_comm]
          refine add_le_add (mul_le_mul_left (ENNReal.ofReal_le_ofReal hμ) _) (mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _)
          have h5 : beside_known J w (M.C h)⁻¹ + N * (φ * J.card) ≤ m * (2 * ((J.card : ℝ) - 1)) := by
            have := mul_le_mul_of_nonneg_right h2 (show (0 : ℝ) ≤ J.card by positivity)
            have := mul_le_mul_of_nonneg_left (show (J.card : ℝ) ≤ 2 * ((J.card : ℝ) - 1) by linarith) hm.le
            nlinarith [hK w]
          calc _ ≤ N * (b * (m * (2 * ((J.card : ℝ) - 1)) / (2 * m) ^ 2)) := by gcongr
            _ = z := by rw [hz]; field_simp
      _ = _ := by rw [lintegral_add_left (ml.const_mul _), lintegral_const_mul _ ml, lintegral_mul_const _ b', M.bel_one, one_mul]
  have h5 : ENNReal.ofReal z ≤ ENNReal.ofReal (5 / 4) * V := by
    rw [two_mul, ENNReal.ofReal_add z0 z0] at h4
    exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h4
  have h6 : z = 5 / 4 * (2 / 5 * ((J.card : ℝ) - 1) * (b * N / m)) := by rw [hz]; field_simp; ring
  rw [h6, ENNReal.ofReal_mul (by norm_num)] at h5
  exact (ENNReal.mul_le_mul_iff_right (by simp) ENNReal.ofReal_ne_top).1 h5
end Any

/-! ### The chain of places: within a constant of any agent, from any width of belief -/

section Chain
variable {k O H : Type*} [Fintype k] [DecidableEq k] [Fintype O] [MeasurableSpace H] {L N : ℕ} {Y p lo hi : ℝ} {A : Matrix (Fin L) (Fin L) ℝ} {r : O → ℝ} {ξ : O → Fin L → k → ℝ} {h0 : ∀ o, 0 ≤ r o} {h1 : ∑ o, r o = 1} {J : Finset k} {c : k → Fin L → ℝ}

lemma off_shape (hA : A.PosDef) (y : Fin L → ℝ) (t : ℝ) : (fun l => y l - t * shape A l) ⬝ᵥ A *ᵥ (fun l => y l - t * shape A l) = y ⬝ᵥ A *ᵥ y - 2 * (t * ∑ l, y l) + bend A * t ^ 2 := by
  have hs : A *ᵥ shape A = fun _ => 1 := (undo hA _).1
  have e1 : (fun l => y l - t * shape A l) = y - t • shape A := by ext l; simp
  have e2 : y ⬝ᵥ A *ᵥ shape A = ∑ l, y l := by rw [hs]; simp [dotProduct]
  have e3 : shape A ⬝ᵥ A *ᵥ y = ∑ l, y l := by rw [form_swap hA.1, e2]
  have e4 : shape A ⬝ᵥ A *ᵥ shape A = bend A := by rw [hs, bend, dotProduct_comm]
  rw [e1]
  simp only [mulVec_sub, dotProduct_sub, sub_dotProduct, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, e2, e3, e4]; ring

lemma chain_far (hA : A.PosDef) (hL : 0 < L) (u : Fin L → k → ℝ) (v : k → ℝ) : bend A / 2 * ∑ j, (v j - (∑ l, u l j) / bend A) ^ 2 ≤ summit A r ξ v - (chain A r ξ h0 h1).pay v u := by
  have b0 := bend_pos hA hL
  rw [chain_loss hA, div_mul_eq_mul_div, div_eq_inv_mul, one_div]
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  rw [mul_sum]
  refine sum_le_sum fun j _ => ?_
  rw [off_shape hA (fun l => u l j)]
  have h2 := off_shape hA (fun l => u l j) ((∑ l, u l j) / bend A)
  have h3 := form_nonneg hA fun l => u l j - (∑ l, u l j) / bend A * shape A l
  rw [h2] at h3
  set S := ∑ l, u l j
  have e1 : bend A * (v j - S / bend A) ^ 2 = bend A * v j ^ 2 - 2 * (v j * S) + S * S / bend A := by field_simp; ring
  have e2 : (fun l => u l j) ⬝ᵥ A *ᵥ (fun l => u l j) - 2 * (S / bend A * S) + bend A * (S / bend A) ^ 2 = (fun l => u l j) ⬝ᵥ A *ᵥ (fun l => u l j) - S * S / bend A := by field_simp; ring
  rw [e2] at h3; rw [e1]; linarith

lemma chain_up (hA : A.PosDef) (v : k → ℝ) (u) : (chain A r ξ h0 h1).pay v u ≤ summit A r ξ v := by
  have := chain_loss (r := r) (ξ := ξ) (h0 := h0) (h1 := h1) hA v u
  have h : 0 ≤ ∑ j, (fun l => u l j - v j * shape A l) ⬝ᵥ A *ᵥ fun l => u l j - v j * shape A l := sum_nonneg fun j _ => form_nonneg hA _
  linarith

lemma summit_meas : Measurable (summit A r ξ) := ((meas_dot measurable_id measurable_id).const_mul _).add (meas_dot measurable_const measurable_id)

/-- **A floor for any agent in a chain of places**, whatever its walk costs, if that is `lo` a place at the least; with kicks of any kind in the directions not looked at. -/
theorem chain_floor (hA : A.PosDef) (hY : 0 < Y) (hL : 0 < L) (hN : 0 < N) (hlo : 0 < lo) (hl : ∀ x : Fin L → ℝ, lo * (x ⬝ᵥ x) ≤ x ⬝ᵥ A *ᵥ x) (hξ : ∀ o l, ∀ j ∈ J, ξ o l j = 0) (M : Mind k H Y) {σ : ℕ → H → Fin L → k → ℝ} (hσ : ∀ n, Measurable (σ n)) (hJ : 2 ≤ J.card) (hp : 0 < p) {h : H}
    (hk : ∀ y : k → ℝ, (∀ j ∉ J, y j = 0) → y ⬝ᵥ (M.C h)⁻¹ *ᵥ y ≤ p * (y ⬝ᵥ y)) :
    ENNReal.ofReal (((J.card : ℝ) - 1) / 5 * min (Y * √(bend A * lo * N)) (bend A * N / p)) ≤ ∫⁻ w, M.bel h w * (chain A r ξ h0 h1).lose M (summit A r ξ) σ N w h := by
  have b0 := bend_pos hA hL
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hJ' : (2 : ℝ) ≤ J.card := by exact_mod_cast hJ
  have tells : ∀ w u o, ∑ j ∈ J, beside J w j ⬝ᵥ (chain A r ξ h0 h1).told Y L u o *ᵥ beside J w j ≤ 2 / lo / Y ^ 2 * (summit A r ξ w - (chain A r ξ h0 h1).pay w u) + 0 * J.card := fun w u o => by
    have e : (chain A r ξ h0 h1).told Y L u o = ∑ l : Fin L, (Y ^ 2)⁻¹ • vecMulVec (u l + ξ o l) (u l + ξ o l) := by
      simp only [Body.told, chain, sum_range, Fin.is_lt, dite_true, Fin.eta]
    have e1 : ∀ j ∈ J, ∀ l, (u l + ξ o l) ⬝ᵥ beside J w j = beside J w j ⬝ᵥ fun j => u l j - w j * shape A l := fun j hj l => by
      have h2 : ξ o l ⬝ᵥ beside J w j = 0 := Finset.sum_eq_zero fun i _ => by
        by_cases hi : i ∈ J
        · rw [hξ o l i hi, zero_mul]
        · simp [beside, hi]
      have h3 : (fun j => u l j - w j * shape A l) = u l - shape A l • w := by ext; simp; ring
      rw [add_dotProduct, h2, add_zero, h3, dotProduct_sub, dotProduct_smul, beside_self w hj, smul_zero, sub_zero, dotProduct_comm]
    rw [chain_loss hA]
    calc _ = (Y ^ 2)⁻¹ * ∑ l, ∑ j ∈ J, (beside J w j ⬝ᵥ fun j => u l j - w j * shape A l) ^ 2 := by
          rw [sum_comm, mul_sum]
          refine Finset.sum_congr rfl fun j hj => ?_
          rw [e, sum_mulVec, dotProduct_sum, mul_sum]
          exact Finset.sum_congr rfl fun l _ => by rw [smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul, e1 j hj]
      _ ≤ (Y ^ 2)⁻¹ * ∑ l, ∑ j, (u l j - w j * shape A l) ^ 2 := by
          refine mul_le_mul_of_nonneg_left (sum_le_sum fun l _ => (beside_sum w _).trans ?_) (by positivity)
          exact sum_le_sum_of_subset_of_nonneg (subset_univ J) fun j _ _ => sq_nonneg _
      _ = (Y ^ 2)⁻¹ * ∑ j, (fun l => u l j - w j * shape A l) ⬝ᵥ fun l => u l j - w j * shape A l := by
          rw [sum_comm]; simp only [dotProduct, ← sq]
      _ ≤ (Y ^ 2)⁻¹ * ∑ j, lo⁻¹ * ((fun l => u l j - w j * shape A l) ⬝ᵥ A *ᵥ fun l => u l j - w j * shape A l) := by
          refine mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => ?_) (by positivity)
          rw [← div_eq_inv_mul, le_div_iff₀ hlo, mul_comm]; exact hl _
      _ = _ := by rw [← mul_sum]; field_simp; ring
  have first : ∀ h u, ENNReal.ofReal (bend A / 2 * ∑ j, M.C h j j) ≤ lacks (chain A r ξ h0 h1) M (summit A r ξ) h u := fun h u => first_any _ M hY (by positivity) _ (chain_far hA hL u) h
  have key : ∀ m, 0 < m → bend A / lo * N ≤ (Y * m) ^ 2 → p ≤ m → ENNReal.ofReal (((J.card : ℝ) - 1) / 5 * (bend A * N / m)) ≤ ∫⁻ w, M.bel h w * (chain A r ξ h0 h1).lose M (summit A r ξ) σ N w h := fun m hm h2 h3 => by
    have h4 := floor_any (N := N) (J := J) (r := 2 / lo) (φ := 0) _ M hY (by positivity : 0 ≤ bend A / 2) (by positivity) le_rfl summit_meas (chain_up hA) first tells hσ hJ hp.le hk hm (le_trans (le_of_eq (by field_simp)) h2) (by simpa using h3)
    refine le_trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_)) h4
    ring
  have j0 : 0 ≤ ((J.card : ℝ) - 1) / 5 := by linarith
  set R := √(bend A * lo * N) with hR
  have R0 : 0 < R := Real.sqrt_pos.2 (by positivity)
  have RR : R ^ 2 = bend A * lo * N := Real.sq_sqrt (by positivity)
  rcases le_total p (R / (Y * lo)) with hc | hc
  · refine le_trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left ((min_le_left _ _).trans (le_of_eq ?_)) j0)) (key (R / (Y * lo)) (by positivity) (le_of_eq ?_) hc)
    · field_simp; linarith
    · field_simp; linarith
  · refine le_trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (min_le_right _ _) j0)) (key p hp ?_ le_rfl)
    have h2 : R / lo ≤ Y * p := by
      rw [div_le_iff₀ (by positivity)] at hc ⊢; linarith
    refine le_trans (le_of_eq ?_) (pow_le_pow_left₀ (by positivity) h2 2)
    rw [div_pow, RR]; field_simp

/-! The agent. -/

/-- The best places by the mean, and in each direction `j` a sway along its own line `c j`, `E j` wide. -/
noncomputable def reach (A : Matrix (Fin L) (Fin L) ℝ) (c : k → Fin L → ℝ) (M : Mind k H Y) (E : k → ℚ) (h : H) : Fin L → k → ℝ := fun l j => M.mean h j * shape A l + E j * c j l

/-- Lines that are of length 1 and apart find no more than there is. -/
lemma lines_find (hc : ∀ i j, c i ⬝ᵥ c j = if i = j then 1 else 0) (x : Fin L → ℝ) : ∑ i, (c i ⬝ᵥ x) ^ 2 ≤ x ⬝ᵥ x := by
  set z : Fin L → ℝ := ∑ i, (c i ⬝ᵥ x) • c i with hz
  have h1 : z ⬝ᵥ x = ∑ i, (c i ⬝ᵥ x) ^ 2 := by simp only [hz, sum_dotProduct, smul_dotProduct, smul_eq_mul, sq]
  have h2 : z ⬝ᵥ z = ∑ i, (c i ⬝ᵥ x) ^ 2 := by
    rw [hz]
    simp only [sum_dotProduct, dotProduct_sum, smul_dotProduct, dotProduct_smul, smul_eq_mul, hc, mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ, ite_true, sq]
  have h3 : 0 ≤ (x - z) ⬝ᵥ (x - z) := sum_nonneg fun i _ => mul_self_nonneg _
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm x z, h1, h2] at h3; linarith

noncomputable abbrev plain (A : Matrix (Fin L) (Fin L) ℝ) (k : Type*) [Fintype k] [DecidableEq k] : Body k (Fin L → k → ℝ) Unit L := chain A (fun _ => 1) (fun _ _ => 0) (fun _ => zero_le_one) (by simp)
noncomputable abbrev top_of (A : Matrix (Fin L) (Fin L) ℝ) (k : Type*) [Fintype k] : (k → ℝ) → ℝ := summit A (fun _ : Unit => 1) fun _ _ => 0

/-- **All that `rolling` asks is met by the chain of places**, for any cost of the walk. -/
lemma chain_ways (hA : A.PosDef) (hY : 0 < Y) (hc : ∀ i j, c i ⬝ᵥ c j = if i = j then 1 else 0) (hs : ∀ j, c j ⬝ᵥ shape A = 0) (hh : ∀ j, c j ⬝ᵥ A *ᵥ c j ≤ hi) (hL : 0 < L) (M : Mind k H Y) :
    Ways (plain A k) M (top_of A k) (fun l : k => Pi.single l √(bend A)) 0 (reach A c M) (fun E => ∑ j, hi / 2 * (E j : ℝ) ^ 2) (fun _ _ => 1) (fun E _ => diagonal fun j => (E j : ℝ) ^ 2 / Y ^ 2) where
  hY := hY
  hε := le_rfl
  mtop := summit_meas
  up := chain_up hA
  bends m := ⟨bend A • m, fun v => le_of_eq (by
    have b0 := bend_pos hA hL
    have e : 1 / 2 * ∑ l : k, (Pi.single l √(bend A) ⬝ᵥ (v - m)) ^ 2 = bend A / 2 * ((v - m) ⬝ᵥ (v - m)) := by
      simp only [single_dotProduct, mul_pow, Real.sq_sqrt b0.le, ← mul_sum]; simp only [dotProduct, ← sq]; ring
    rw [e]
    simp only [summit, PricedEpisodes.Checks.drift, sum_const_zero, smul_zero, zero_dotProduct, dotProduct_sub, sub_dotProduct, smul_dotProduct, smul_eq_mul, dotProduct_comm v m]; ring)⟩
  mway E := Measurable.of_eval fun l => Measurable.of_eval fun j => (((measurable_pi_apply j).comp M.mmean).mul_const _).add_const _
  costs E h := by
    rw [chain_loss hA, mul_sum]
    refine sum_le_sum fun j _ => ?_
    have e : (fun l => reach A c M E h l j - M.mean h j * shape A l) = (E j : ℝ) • c j := by ext l; simp [reach]
    rw [e, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul]
    nlinarith [mul_le_mul_of_nonneg_left (hh j) (sq_nonneg (E j : ℝ))]
  chance _ _ _ := rfl
  hT E o := PosSemidef.diagonal fun j => by positivity
  tells E h o y := by
    have e : (plain A k).told Y L (reach A c M E h) o = ∑ l : Fin L, (Y ^ 2)⁻¹ • vecMulVec (reach A c M E h l) (reach A c M E h l) := by
      simp only [Body.told, chain, sum_range, Fin.is_lt, dite_true, Fin.eta, add_zero]
    have h2 : ∀ i, c i ⬝ᵥ (fun l => reach A c M E h l ⬝ᵥ y) = E i * y i := fun i => by
      have e1 : (fun l => reach A c M E h l ⬝ᵥ y) = (M.mean h ⬝ᵥ y) • shape A + ∑ j, (E j * y j) • c j := by
        ext l; simp only [reach, dotProduct, Pi.add_apply, Pi.smul_apply, Finset.sum_apply, smul_eq_mul, sum_mul, ← sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [e1, dotProduct_add, dotProduct_smul, hs, dotProduct_sum]; simp [dotProduct_smul, hc]
    have h3 := lines_find hc fun l => reach A c M E h l ⬝ᵥ y
    simp only [h2] at h3
    rw [e, diag_form, sum_mulVec, dotProduct_sum]
    simp only [smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul, ← mul_sum]
    calc _ = (Y ^ 2)⁻¹ * ∑ j, ((E j : ℝ) * y j) ^ 2 := by rw [mul_sum]; exact Finset.sum_congr rfl fun j _ => by rw [mul_pow]; field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left (h3.trans (le_of_eq (by simp only [dotProduct, ← sq]))) (by positivity)
/-- There are such lines wherever an episode has more places than `v` has directions. -/
lemma lines_are (hL : Fintype.card k < L) (s : Fin L → ℝ) : ∃ c : k → Fin L → ℝ, (∀ i j, c i ⬝ᵥ c j = if i = j then 1 else 0) ∧ ∀ j, c j ⬝ᵥ s = 0 := by
  classical
  set s' : EuclideanSpace ℝ (Fin L) := WithLp.toLp 2 s
  set W := (ℝ ∙ s')ᗮ
  have h1 : Module.finrank ℝ (ℝ ∙ s') + Module.finrank ℝ W = L := by
    have := Submodule.finrank_add_finrank_orthogonal (ℝ ∙ s'); simpa using this
  have h2 : Module.finrank ℝ (ℝ ∙ s') ≤ 1 := (finrank_span_le_card ({s'} : Set (EuclideanSpace ℝ (Fin L)))).trans (by simp)
  obtain ⟨e⟩ : Nonempty (k ↪ Fin (Module.finrank ℝ W)) := Function.Embedding.nonempty_of_card_le (by simp; omega)
  set b := stdOrthonormalBasis ℝ W
  have hin : ∀ x y : EuclideanSpace ℝ (Fin L), inner ℝ x y = (WithLp.ofLp x) ⬝ᵥ (WithLp.ofLp y) := fun x y => by
    rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm]; simp
  refine ⟨fun j => WithLp.ofLp (b (e j) : EuclideanSpace ℝ (Fin L)), fun i j => ?_, fun j => ?_⟩
  · rw [← hin]
    have := orthonormal_iff_ite.1 b.orthonormal (e i) (e j)
    rw [Submodule.coe_inner] at this
    rw [this]; simp [e.injective.eq_iff]
  · have := (Submodule.mem_orthogonal_singleton_iff_inner_left (𝕜 := ℝ)).1 (b (e j)).2
    rw [hin] at this; exact this

lemma straight_doubt (hb : 0 ≤ bend A) (P : Matrix k k ℝ) : PricedEpisodes.doubt (fun l : k => Pi.single l √(bend A)) P = bend A / 2 * ∑ j, P⁻¹ j j := by
  have h : ∀ l : k, Pi.single l √(bend A) ⬝ᵥ P⁻¹ *ᵥ Pi.single l √(bend A) = bend A * P⁻¹ l l := fun l => by
    simp only [mulVec_single, dotProduct_smul, single_dotProduct, col_apply, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
    rw [mul_right_comm, Real.mul_self_sqrt hb]
  simp only [PricedEpisodes.doubt, h, ← mul_sum]; ring

/-- One episode of sways, `E` wide in every direction, and then the mean. -/
lemma sway_once (hb : 0 ≤ bend A) (hY : 0 < Y) (hN : 0 < N) (hp : 0 < p) (E : ℚ) :
    plan (fun l : k => Pi.single l √(bend A)) 0 (fun E : k → ℚ => ∑ j, hi / 2 * (E j : ℝ) ^ 2) (fun _ (_ : Unit) => 1) (fun E _ => diagonal fun j => (E j : ℝ) ^ 2 / Y ^ 2) 0 N [fun _ => E] (p • 1) ≤
      bend A / 2 * (Fintype.card k / p) + Fintype.card k * (hi / 2 * (E : ℝ) ^ 2 + N * (bend A / 2) / (p + (E : ℝ) ^ 2 / Y ^ 2)) := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  set g : k → k → ℝ := fun l => Pi.single l √(bend A) with hg
  set T : (k → ℚ) → Matrix k k ℝ := fun E => diagonal fun j => (E j : ℝ) ^ 2 / Y ^ 2 with hT
  have h2 := plan_held (g := g) (ε := 0) (e := fun E : k → ℚ => ∑ j, hi / 2 * (E j : ℝ) ^ 2) (c := fun _ (_ : Unit) => 1) (T := T) (i₀ := 0) (by simp) (by simp) (fun _ => E) (n + 1) 1 (p • 1)
  simp only [List.replicate_one] at h2
  have T0 : T 0 = 0 := by simp [hT]
  have inv : ∀ {q : ℝ}, 0 < q → ∀ j, (q • (1 : Matrix k k ℝ))⁻¹ j j = 1 / q := fun {q} hq j => by
    rw [inv_eq_right_inv (show (q • (1 : Matrix k k ℝ)) * (q⁻¹ • 1) = 1 by rw [smul_mul_smul_comm, one_mul, mul_inv_cancel₀ hq.ne', one_smul])]; simp
  have TE : T (fun _ => E) = ((E : ℝ) ^ 2 / Y ^ 2) • 1 := by simp only [hT]; rw [smul_one_eq_diagonal]
  have e0 : known_by (T fun _ => E) 0 (p • (1 : Matrix k k ℝ)) 1 0 = p • 1 := by simp [known_by]
  have e1 : ∀ m : ℕ, known_by (T fun _ => E) 0 (p • (1 : Matrix k k ℝ)) 1 (m + 1) = (p + (E : ℝ) ^ 2 / Y ^ 2) • 1 := fun m => by
    simp only [known_by, TE, show min (m + 1) 1 = 1 by omega, smul_zero, add_zero, Nat.cast_one, one_smul, add_smul]
  have d1 : ∀ {q : ℝ}, 0 < q → PricedEpisodes.doubt g (q • 1) = bend A / 2 * (Fintype.card k / q) := fun {q} hq => by
    rw [hg, straight_doubt hb]; simp only [inv hq, sum_const, card_univ, nsmul_eq_mul]; ring
  rw [h2, held, sum_range_succ', T0, e0, d1 hp]
  simp only [e1, d1 (show 0 < p + (E : ℝ) ^ 2 / Y ^ 2 by positivity), sum_const, card_range, card_univ, nsmul_eq_mul, show min (n + 1) 1 = 1 by omega]
  have : 0 ≤ bend A / 2 * (Fintype.card k / (p + (E : ℝ) ^ 2 / Y ^ 2)) := by positivity
  have e3 : (Fintype.card k : ℝ) * (hi / 2 * (E : ℝ) ^ 2 + ((n + 1 : ℕ) : ℝ) * (bend A / 2) / (p + (E : ℝ) ^ 2 / Y ^ 2)) = Fintype.card k * (hi / 2 * (E : ℝ) ^ 2) + ((n + 1 : ℕ) : ℝ) * (bend A / 2 * (Fintype.card k / (p + (E : ℝ) ^ 2 / Y ^ 2))) := by ring
  rw [e3]; push_cast; linarith

/-- **A chain of places, more of them than directions of `v`, whatever the walk costs: within `1 + 15 √(hi / lo)` times of any agent**, from any width of belief, any mean, any number of episodes; nothing else is asked and nothing stands beside. `lo`, `hi`: the least and the most a place costs, `lo |x|² ≤ x · A x ≤ hi |x|²`. The way there is in it: the body of `PricedEpisodes.Checks.walk`. -/
theorem chain_any [Nonempty k] (hA : A.PosDef) (hY : 0 < Y) (hlo : 0 < lo) (hl : ∀ x : Fin L → ℝ, lo * (x ⬝ᵥ x) ≤ x ⬝ᵥ A *ᵥ x) (hu : ∀ x : Fin L → ℝ, x ⬝ᵥ A *ᵥ x ≤ hi * (x ⬝ᵥ x)) (hk : 2 ≤ Fintype.card k) (hL : Fintype.card k < L) (M : Mind k H Y) {η : ℕ → ℝ} (hη : ∀ n, 0 < η n) :
    ∃ σ₀ : ℕ → H → Fin L → k → ℝ, (∀ n, Measurable (σ₀ n)) ∧ ∀ (σ : ℕ → H → Fin L → k → ℝ), (∀ n, Measurable (σ n)) → ∀ (N : ℕ) (h : H) (p : ℝ), 0 < p → (M.C h)⁻¹ = p • 1 →
      ∫⁻ w, M.bel h w * (plain A k).lose M (top_of A k) σ₀ N w h ≤ ENNReal.ofReal (1 + 15 * √(hi / lo)) * (∫⁻ w, M.bel h w * (plain A k).lose M (top_of A k) σ N w h) + ENNReal.ofReal (∑ m ∈ range N, η m) := by
  have L0 : 0 < L := by omega
  obtain ⟨c, c1, c2⟩ := lines_are hL (shape A)
  have hh : ∀ j, c j ⬝ᵥ A *ᵥ c j ≤ hi := fun j => (hu _).trans (le_of_eq (by rw [c1]; simp))
  have hlh : lo ≤ hi := by obtain ⟨j⟩ := ‹Nonempty k›; exact (le_trans (le_of_eq (by rw [c1]; simp)) (hl (c j))).trans (hh j)
  have h0 : 0 < hi := hlo.trans_le hlh
  have b0 := bend_pos hA L0
  have Q := chain_ways hA hY c1 c2 hh L0 M
  obtain ⟨σ₀, s1, s2⟩ := rolling_ok (S := {l : List (k → ℚ) | l = [] ∨ ∃ E, l = [E]}) (i₀ := 0) Q.mway (Or.inl rfl) (fun n _ h => plan_nonneg Q h n _ _ (M.pos h).inv) hη
  refine ⟨σ₀, s1, fun σ hσ N h p hp hP => ?_⟩
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp [Body.lose]
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set d : ℝ := ((Fintype.card k : ℕ) : ℝ) with hd
  have d2 : (2 : ℝ) ≤ d := by rw [hd]; exact_mod_cast hk
  have form : ∀ y : k → ℝ, y ⬝ᵥ (M.C h)⁻¹ *ᵥ y = p * (y ⬝ᵥ y) := fun y => by rw [hP, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  set V := ∫⁻ w, M.bel h w * (plain A k).lose M (top_of A k) σ N w h with hV
  set R := √(bend A * hi * N) with hR
  have R0 : 0 < R := Real.sqrt_pos.2 (by positivity)
  have RR : R * R = bend A * hi * N := Real.mul_self_sqrt (by positivity)
  -- what the agent loses
  have key : ∀ E : ℚ, ∫⁻ w, M.bel h w * (plain A k).lose M (top_of A k) σ₀ N w h ≤ ENNReal.ofReal (bend A / 2 * (d / p) + d * (hi / 2 * (E : ℝ) ^ 2 + N * (bend A / 2) / (p + (E : ℝ) ^ 2 / Y ^ 2)) + ∑ m ∈ range N, η m) := fun E => by
    have h2 := rolling Q (S := {l : List (k → ℚ) | l = [] ∨ ∃ E, l = [E]}) (by rintro l (rfl | ⟨E, rfl⟩) <;> exact Or.inl rfl) s1 (fun n => (hη n).le) s2 N h (Or.inr ⟨fun _ => E, rfl⟩)
    rw [hP] at h2
    exact h2.trans (ENNReal.ofReal_le_ofReal (add_le_add (sway_once b0.le hY hN hp E) le_rfl))
  have up : ∫⁻ w, M.bel h w * (plain A k).lose M (top_of A k) σ₀ N w h ≤ ENNReal.ofReal (bend A / 2 * (d / p) + d * min (3 / 2 * (Y * R)) (bend A * N / (2 * p)) + ∑ m ∈ range N, η m) := by
    rcases le_total (3 / 2 * (Y * R)) (bend A * N / (2 * p)) with hm | hm
    · rw [min_eq_left hm]
      set x := Y * R / hi with hx
      have x0 : 0 < x := by positivity
      obtain ⟨E, e1, e2⟩ := exists_rat_btwn (Real.sqrt_lt_sqrt x0.le (by linarith : x < 2 * x))
      have E0 : (0 : ℝ) < E := (Real.sqrt_pos.2 x0).trans e1
      have e3 : x ≤ (E : ℝ) ^ 2 := ((Real.sqrt_lt' E0).1 e1).le
      have e4 : (E : ℝ) ^ 2 ≤ 2 * x := ((Real.lt_sqrt E0.le).1 e2).le
      refine (key E).trans (ENNReal.ofReal_le_ofReal ?_)
      have e5 : N * (bend A / 2) / (p + (E : ℝ) ^ 2 / Y ^ 2) ≤ Y * R / 2 := by
        have h3 : x / Y ^ 2 ≤ p + (E : ℝ) ^ 2 / Y ^ 2 := by
          have : x / Y ^ 2 ≤ (E : ℝ) ^ 2 / Y ^ 2 := by gcongr
          linarith
        refine (div_le_div_of_nonneg_left (by positivity) (by positivity) h3).trans (le_of_eq ?_)
        rw [hx]; field_simp; linarith
      have e6 : hi / 2 * (E : ℝ) ^ 2 ≤ Y * R := by
        have : hi / 2 * (2 * x) = Y * R := by rw [hx]; field_simp
        have := mul_le_mul_of_nonneg_left e4 (show 0 ≤ hi / 2 by positivity)
        linarith
      have := mul_le_mul_of_nonneg_left (show hi / 2 * (E : ℝ) ^ 2 + N * (bend A / 2) / (p + (E : ℝ) ^ 2 / Y ^ 2) ≤ 3 / 2 * (Y * R) by linarith) (show 0 ≤ d by linarith)
      linarith
    · rw [min_eq_right hm]
      refine (key 0).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
      have : hi / 2 * ((0 : ℚ) : ℝ) ^ 2 + N * (bend A / 2) / (p + ((0 : ℚ) : ℝ) ^ 2 / Y ^ 2) = bend A * N / (2 * p) := by simp; field_simp
      rw [this]
  -- what any agent loses
  have lo' := chain_floor (J := univ) (k := k) (A := A) (r := fun _ : Unit => 1) (ξ := fun _ _ => 0) (h0 := fun _ => zero_le_one) (h1 := by simp) hA hY L0 hN hlo hl (fun _ _ _ _ => rfl) M hσ (by simpa using hk) hp (h := h) (fun y _ => (form y).le)
  have fi : ENNReal.ofReal (bend A / 2 * (d / p)) ≤ V := by
    obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
    rw [hV, lose_is _ M summit_meas hσ]
    refine le_trans (le_of_eq ?_) ((first_any (plain A k) M hY (by positivity : 0 ≤ bend A / 2) _ (chain_far hA L0 (σ n h)) h).trans le_self_add)
    have e : ∀ j, M.C h j j = 1 / p := fun j => by
      have h3 : M.C h = p⁻¹ • 1 := by
        rw [← nonsing_inv_nonsing_inv (M.C h) ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit), hP]
        exact inv_eq_right_inv (by rw [smul_mul_smul_comm, one_mul, mul_inv_cancel₀ hp.ne', one_smul])
      rw [h3]; simp
    simp only [e, sum_const, card_univ, nsmul_eq_mul]; rw [hd]; congr 1; ring
  rw [card_univ, ← hd] at lo'
  set ρ := √(hi / lo) with hρ
  have ρ1 : 1 ≤ ρ := Real.one_le_sqrt.2 ((one_le_div hlo).2 hlh)
  set c' := min (Y * √(bend A * lo * N)) (bend A * N / p) with hc'
  have c0 : 0 ≤ c' := le_min (by positivity) (by positivity)
  have eR : R = ρ * √(bend A * lo * N) := by
    rw [hR, hρ, ← Real.sqrt_mul (by positivity)]; congr 1; field_simp
  have h3 : min (3 / 2 * (Y * R)) (bend A * N / (2 * p)) ≤ 3 / 2 * ρ * c' := by
    rw [hc', mul_min_of_nonneg _ _ (by positivity)]
    refine min_le_min (le_of_eq (by rw [eR]; ring)) ?_
    have e : bend A * N / (2 * p) = 1 / 2 * (bend A * N / p) := by field_simp
    rw [e]; have : 0 ≤ bend A * N / p := by positivity
    nlinarith
  have h4 : d * min (3 / 2 * (Y * R)) (bend A * N / (2 * p)) ≤ 15 * ρ * ((d - 1) / 5 * c') := by
    refine (mul_le_mul_of_nonneg_left h3 (by linarith)).trans ?_
    have : 0 ≤ ρ * c' := by positivity
    nlinarith
  have l0 : 0 ≤ (d - 1) / 5 * c' := mul_nonneg (by linarith) c0
  have F0 : 0 ≤ bend A / 2 * (d / p) := by positivity
  refine up.trans ((ENNReal.ofReal_le_ofReal (add_le_add (add_le_add le_rfl h4) le_rfl)).trans ?_)
  refine ENNReal.ofReal_add_le.trans (add_le_add ?_ le_rfl)
  rw [ENNReal.ofReal_add F0 (by positivity), ENNReal.ofReal_mul (show 0 ≤ 15 * ρ by positivity), ENNReal.ofReal_add zero_le_one (by positivity), add_mul, ENNReal.ofReal_one, one_mul]
  exact add_le_add fi (mul_le_mul_right lo' _)
/-- What a walk costs lies between `q` and `q + ρ (1 + |α|)²` a place, for any number of places. -/
lemma walk_costs {α q ρ : ℝ} (hρ : 0 ≤ ρ) (x : Fin L → ℝ) : q * (x ⬝ᵥ x) ≤ x ⬝ᵥ PricedEpisodes.Checks.walk L α q ρ *ᵥ x ∧ x ⬝ᵥ PricedEpisodes.Checks.walk L α q ρ *ᵥ x ≤ (q + ρ * (1 + |α|) ^ 2) * (x ⬝ᵥ x) := by
  rw [PricedEpisodes.Checks.walk_form]
  set b : Fin L → ℝ := fun l => ∑ j : Fin L, if (j : ℕ) + 1 = l then x j else 0 with hb
  have xx : x ⬝ᵥ x = ∑ l, x l ^ 2 := by simp only [dotProduct, ← sq]
  have hbx : ∑ l, b l ^ 2 ≤ ∑ l, x l ^ 2 := by
    have h1 : ∀ l, b l ^ 2 = ∑ j : Fin L, if (j : ℕ) + 1 = l then x j ^ 2 else 0 := fun l => by
      by_cases h : ∃ j : Fin L, (j : ℕ) + 1 = l
      · obtain ⟨j, hj⟩ := h
        have e : ∀ i : Fin L, ((i : ℕ) + 1 = l) ↔ i = j := fun i => ⟨fun h => Fin.ext (by omega), fun h => h ▸ hj⟩
        simp only [hb, e, sum_ite_eq', mem_univ, ite_true]
      · push Not at h
        simp [hb, h]
    simp only [h1]
    rw [sum_comm]
    refine sum_le_sum fun j _ => ?_
    by_cases h : (j : ℕ) + 1 < L
    · have e : ∀ l : Fin L, ((j : ℕ) + 1 = l) ↔ (⟨(j : ℕ) + 1, h⟩ : Fin L) = l := fun l => by rw [Fin.ext_iff]
      simp only [e, sum_ite_eq, mem_univ, ite_true]; exact le_rfl
    · rw [Finset.sum_eq_zero fun l _ => ite_eq_right (by have := l.2; omega)]; exact sq_nonneg _
  have each : ∀ l, (x l - α * b l) ^ 2 ≤ (1 + |α|) * (x l ^ 2 + |α| * b l ^ 2) := fun l => by
    have h1 : -(2 * (x l * (α * b l))) ≤ |α| * (x l ^ 2 + b l ^ 2) := by
      have h2 : -(2 * (x l * (α * b l))) ≤ |α| * (2 * |x l * b l|) := by
        have := neg_abs_le (α * (x l * b l)); rw [abs_mul] at this; linarith
      refine h2.trans (mul_le_mul_of_nonneg_left ?_ (abs_nonneg _))
      rw [abs_mul]; nlinarith [sq_nonneg (|x l| - |b l|), sq_abs (x l), sq_abs (b l)]
    have h3 : α ^ 2 = |α| ^ 2 := (sq_abs α).symm
    calc (x l - α * b l) ^ 2 = x l ^ 2 + -(2 * (x l * (α * b l))) + α ^ 2 * b l ^ 2 := by ring
      _ ≤ x l ^ 2 + |α| * (x l ^ 2 + b l ^ 2) + |α| ^ 2 * b l ^ 2 := by rw [h3]; linarith
      _ = _ := by ring
  constructor
  · rw [xx, mul_sum]; exact sum_le_sum fun l _ => by have := mul_nonneg hρ (sq_nonneg (x l - α * b l)); linarith
  · have h1 := sum_le_sum fun l (_ : l ∈ univ) => each l
    rw [← mul_sum, sum_add_distrib, ← mul_sum] at h1
    have h2 : (1 + |α|) * (∑ l, x l ^ 2 + |α| * ∑ l, b l ^ 2) ≤ (1 + |α|) ^ 2 * ∑ l, x l ^ 2 := by
      have := mul_le_mul_of_nonneg_left hbx (abs_nonneg α)
      have := mul_le_mul_of_nonneg_left (show ∑ l, x l ^ 2 + |α| * ∑ l, b l ^ 2 ≤ (1 + |α|) * ∑ l, x l ^ 2 by linarith) (show 0 ≤ 1 + |α| by positivity)
      nlinarith
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, xx]
    have := mul_le_mul_of_nonneg_left (h1.trans h2) hρ
    linarith
end Chain

/-! ### The price of today's episode alone, with the number of episodes chosen too -/

section Lists
variable {k ι I O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [Fintype O] {g : ι → k → ℝ} {ε : ℝ} {P : Matrix k k ℝ} {n : ℕ}

/-- What is known after `t` episodes that told `T 0, T 1, ..`. -/
def by_then (P : Matrix k k ℝ) (T : ℕ → Matrix k k ℝ) (t : ℕ) : Matrix k k ℝ := P + ∑ s ∈ range t, T s

/-- What ways of any kind lose, an episode each. -/
noncomputable def course (g : ι → k → ℝ) (ε : ℝ) (P : Matrix k k ℝ) (n : ℕ) (e : ℕ → ℝ) (T : ℕ → Matrix k k ℝ) : ℝ := ∑ s ∈ range n, (e s + ε + PricedEpisodes.doubt g (by_then P T s))

/-- It is `plan`, for a list of ways, where telling is sure. -/
theorem plan_course {e : I → ℝ} {c : I → O → ℝ} {T : I → Matrix k k ℝ} {i₀ : I} (h1 : ∀ i, ∑ o, c i o = 1) (n) : ∀ l P, plan g ε e c (fun i _ => T i) i₀ n l P = course g ε P n (fun s => e (l.getD s i₀)) fun s => T (l.getD s i₀) := by
  induction n with
  | zero => intro l P; simp [plan, course]
  | succ n ih =>
    intro l P
    have h2 : ∀ s, l.tail.getD s i₀ = l.getD (s + 1) i₀ := fun s => by cases l <;> simp
    have h3 : l.headD i₀ = l.getD 0 i₀ := by cases l <;> simp
    have h4 : ∀ s, by_then (P + T (l.getD 0 i₀)) (fun s => T (l.getD (s + 1) i₀)) s = by_then P (fun s => T (l.getD s i₀)) (s + 1) := fun s => by
      simp only [by_then, sum_range_succ']; abel
    rw [plan, ← sum_mul, h1, one_mul, ih, course, course, sum_range_succ', h3]
    simp only [h2, h4]
    rw [show by_then P (fun s => T (l.getD s i₀)) 0 = P by simp [by_then]]; ring

/-- **The price of an episode**: every fall that comes after it, at what the plan itself will have told by then. For the first episode, all of them. -/
noncomputable def ahead (g : ι → k → ℝ) (P : Matrix k k ℝ) (n : ℕ) (T : ℕ → Matrix k k ℝ) (s : ℕ) : Matrix k k ℝ := ∑ t ∈ (range n).filter (s < ·), fall g (by_then P T t)

/-- **`own_price` with nothing held fixed**: a plan whose every episode is best by its own price is best among all plans, of any ways in any order, asked for any number of episodes. Pay once, `φ · m`, beside `φ · ahead 0 φ`: no number of episodes stands in it. -/
theorem list_price (hP : P.PosDef) {T T' : ℕ → Matrix k k ℝ} (hT : ∀ s, (T s).PosSemidef) (hT' : ∀ s, (T' s).PosSemidef) {e e' : ℕ → ℝ}
    (h : ∀ s < n, (ahead g P n T s * T' s).trace - e' s ≤ (ahead g P n T s * T s).trace - e s) : course g ε P n e T ≤ course g ε P n e' T' := by
  have pos : ∀ {T : ℕ → Matrix k k ℝ}, (∀ s, (T s).PosSemidef) → ∀ t, (by_then P T t).PosDef := fun hT t => hP.add_posSemidef (posSemidef_sum _ fun s _ => hT s)
  have h1 := sum_le_sum fun t (_ : t ∈ range n) => above_line (g := g) (pos hT t) (pos hT' t)
  have h2 : ∑ t ∈ range n, (fall g (by_then P T t) * (by_then P T' t - by_then P T t)).trace = ∑ s ∈ range n, ((ahead g P n T s * T' s).trace - (ahead g P n T s * T s).trace) := by
    have e1 : ∀ t ∈ range n, (fall g (by_then P T t) * (by_then P T' t - by_then P T t)).trace = ∑ s ∈ range n, if s < t then (fall g (by_then P T t) * (T' s - T s)).trace else 0 := fun t ht => by
      have e2 : by_then P T' t - by_then P T t = ∑ s ∈ range t, (T' s - T s) := by simp only [by_then, sum_sub_distrib]; abel
      rw [e2, Finset.mul_sum, trace_sum, ← sum_filter]
      refine Finset.sum_congr (Finset.ext fun s => ?_) fun _ _ => rfl
      simp only [mem_filter, mem_range] at ht ⊢; omega
    rw [Finset.sum_congr rfl e1, sum_comm]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [← sum_filter, ahead, ← trace_sub, ← mul_sub, Finset.sum_mul, trace_sum]
  have h3 := sum_le_sum fun s (hs : s ∈ range n) => h s (mem_range.1 hs)
  rw [sum_sub_distrib] at h1
  rw [sum_sub_distrib] at h2
  simp only [sum_sub_distrib] at h3
  simp only [course, sum_add_distrib]; linarith

/-- **With `j` held fixed, the way that is best by its own price needn't be best**: 3 episodes, one number, from `P = 1`, a telling of 1 for a tenth. Held 2 episodes it is worth more than the mean by the price that it sets; held 1 it loses less. -/
theorem held_too_long : let g : Unit → Unit → ℝ := fun _ _ => 1
    ((min 3 2 : ℕ) : ℝ) * (1 / 10) < (own g 0 1 3 2 1 * 1).trace ∧ held g 0 0 1 3 1 (1 / 10) 1 < held g 0 0 1 3 2 (1 / 10) 1 := by
  intro g
  have kn : ∀ j t : ℕ, known_by (1 : Matrix Unit Unit ℝ) 0 1 j t = (1 + ((min t j : ℕ) : ℝ)) • 1 := fun j t => by simp only [known_by, smul_zero, add_zero, add_smul, one_smul]
  have iv : ∀ {q : ℝ}, 0 < q → (q • (1 : Matrix Unit Unit ℝ))⁻¹ = q⁻¹ • 1 := fun {q} hq => inv_eq_right_inv (by rw [smul_mul_smul_comm, one_mul, mul_inv_cancel₀ hq.ne', one_smul])
  have dt : ∀ {q : ℝ}, 0 < q → PricedEpisodes.doubt g (q • 1) = 1 / (2 * q) := fun {q} hq => by
    rw [PricedEpisodes.doubt, iv hq]; simp [g, smul_mulVec, dotProduct]
    ring
  have fl : ∀ {q : ℝ}, 0 < q → fall g (q • 1) = (1 / (2 * q ^ 2)) • 1 := fun {q} hq => by
    rw [fall, iv hq]; ext a b; simp [g, smul_mulVec, vecMulVec_apply]; ring
  constructor
  · simp only [own, kn]
    simp only [fun j t : ℕ => fl (show 0 < 1 + ((min t j : ℕ) : ℝ) by positivity)]
    simp [sum_range_succ, trace_add, trace_smul]; norm_num
  · simp only [held, kn]
    simp only [fun j t : ℕ => dt (show 0 < 1 + ((min t j : ℕ) : ℝ) by positivity)]
    simp [sum_range_succ]; norm_num
end Lists

/-! ### `from_any_belief`: what `shown` hides, and a factor in its place -/

section Shown
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y p f κ : ℝ} {a N : ℕ} {q : ℕ → k → ℝ} {J : Finset k} {σ : ℕ → H → k × Bool → k → ℝ}

/-- **`shown` isn't a log where living shows little**: while `N f ≤ p` it is half of `N` times what an episode loses at the start, in every direction that is shown. The root it stands beside is nothing to it. -/
lemma shown_ge (hp : 0 < p) (hf : 0 ≤ f) (h : N * f ≤ p) : Fintype.card k * Jᶜ.card * (N / (2 * p)) ≤ shown J p f N := by
  rw [shown, mul_assoc]
  refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (by positivity)) (by positivity)
  calc (N : ℝ) / (2 * p) = ∑ i ∈ range N, 1 / (2 * p) := by simp [div_eq_mul_inv]
    _ ≤ _ := sum_le_sum fun i hi => by
      have h1 : (i : ℝ) * f ≤ N * f := mul_le_mul_of_nonneg_right (by exact_mod_cast (mem_range.1 hi).le) hf
      exact one_div_le_one_div_of_le (by positivity) (by linarith)

lemma shown_le (hp : 0 < p) (hf : 0 < f) (hN : 0 < N) : ∑ i ∈ range N, 1 / (p + i * f) ≤ 1 / p + 1 / f * (1 + Real.log N) := by
  have h1 := inv_sum_le hN
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  rw [sum_range_succ', add_comm]
  refine add_le_add (by simp) ?_
  calc _ ≤ ∑ i ∈ range n, 1 / f * ((i : ℝ) + 1)⁻¹ := sum_le_sum fun i _ => by
        rw [one_div, one_div, ← mul_inv]
        refine inv_anti₀ (by positivity) ?_
        push_cast; nlinarith
    _ ≤ ∑ i ∈ range (n + 1), 1 / f * ((i : ℝ) + 1)⁻¹ := sum_le_sum_of_subset_of_nonneg (range_mono (by omega)) fun i _ _ => by positivity
    _ ≤ _ := by rw [← mul_sum]; exact mul_le_mul_of_nonneg_left h1 (by positivity)

/-- The floor of the round body in directions that living does show, `φ` an episode at the most. -/
lemma limbs_floor_shown (M : Mind k H Y) (hY : 0 < Y) (hN : 0 < N) (hd : 0 < Fintype.card k) (hp : 0 < p) {φ : ℝ} (hφ : 0 ≤ φ) (hJ : 2 ≤ J.card) (hq : ∀ y : k → ℝ, (∀ j ∉ J, y j = 0) → y ⬝ᵥ told_anyhow Y a q *ᵥ y ≤ φ * (y ⬝ᵥ y)) (hσ : ∀ n, Measurable (σ n)) {h : H}
    (hk : ∀ y : k → ℝ, (∀ j ∉ J, y j = 0) → y ⬝ᵥ (M.C h)⁻¹ *ᵥ y ≤ p * (y ⬝ᵥ y)) :
    ENNReal.ofReal (((J.card : ℝ) - 1) / 5 * min (Y * √(2 * Fintype.card k * N)) (2 * Fintype.card k * N / (p + N * φ))) ≤ ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ N w h := by
  have Q := limbs_ways (a := a) (q := q) M hY
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hd' : (0 : ℝ) < Fintype.card k := by exact_mod_cast hd
  have hJ' : (2 : ℝ) ≤ J.card := by exact_mod_cast hJ
  have tells : ∀ w u o, ∑ j ∈ J, beside J w j ⬝ᵥ (limbs a q).told Y (a + Fintype.card (k × Bool)) u o *ᵥ beside J w j ≤ 2 / Y ^ 2 * (crest a q w - (limbs a q).pay w u) + φ * J.card := fun w u o => by
    have h1 : ∀ j ∈ J, beside J w j ⬝ᵥ (limbs a q).told Y (a + Fintype.card (k × Bool)) u o *ᵥ beside J w j ≤ φ + (Y ^ 2)⁻¹ * ∑ s, (beside J w j ⬝ᵥ (u s - w)) ^ 2 := fun j hj => by
      rw [limbs_told, add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum]
      refine add_le_add ((hq _ fun i hi => by simp [beside, hi]).trans ?_) (le_of_eq ?_)
      · obtain ⟨e1, e2⟩ := beside_norm (J := J) w hj
        rw [e1, e2]
        have : 0 ≤ w j ^ 2 / ∑ i ∈ J, w i ^ 2 := div_nonneg (sq_nonneg _) (sum_nonneg fun _ _ => sq_nonneg _)
        nlinarith
      · rw [mul_sum]
        exact Finset.sum_congr rfl fun s _ => by rw [smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul, dotProduct_sub, beside_self w hj, sub_zero, dotProduct_comm]
    refine (sum_le_sum h1).trans ?_
    rw [sum_add_distrib, sum_const, nsmul_eq_mul, ← mul_sum, sum_comm, limbs_loss, add_comm, mul_comm (J.card : ℝ)]
    refine add_le_add ?_ le_rfl
    calc _ ≤ (Y ^ 2)⁻¹ * ∑ s, ∑ j, (u s j - w j) ^ 2 := mul_le_mul_of_nonneg_left (sum_le_sum fun s _ => (beside_sum w _).trans (sum_le_sum_of_subset_of_nonneg (subset_univ J) fun j _ _ => sq_nonneg _)) (by positivity)
      _ = _ := by field_simp
  have key : ∀ m, 0 < m → 2 * Fintype.card k * N ≤ (Y * m) ^ 2 → p + N * φ ≤ m → ENNReal.ofReal (((J.card : ℝ) - 1) / 5 * (2 * Fintype.card k * N / m)) ≤ ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ N w h := fun m hm h2 h3 => by
    have h4 := floor_any (N := N) (J := J) (r := 2) (φ := φ) _ M hY hd'.le (by norm_num) hφ Q.mtop Q.up (fun h u => first_costs M hY h u) tells hσ hJ hp.le hk hm (le_trans (le_of_eq (by ring)) h2) h3
    refine le_trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_)) h4
    ring
  have j0 : 0 ≤ ((J.card : ℝ) - 1) / 5 := by linarith
  set n : ℝ := 2 * ((Fintype.card k : ℕ) : ℝ) * N with hn
  have n0 : 0 < n := by positivity
  have r0 : 0 < √n := Real.sqrt_pos.2 n0
  have rr : √n ^ 2 = n := Real.sq_sqrt n0.le
  have P0 : 0 < p + N * φ := by positivity
  rcases le_total (p + N * φ) (√n / Y) with hc | hc
  · refine le_trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left ((min_le_left _ _).trans (le_of_eq ?_)) j0)) (key (√n / Y) (by positivity) (le_of_eq ?_) hc)
    · field_simp; linarith
    · field_simp; linarith
  · refine le_trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (min_le_right _ _) j0)) (key _ P0 ?_ le_rfl)
    rw [div_le_iff₀ hY] at hc
    rw [← rr]; exact pow_le_pow_left₀ r0.le (by linarith) 2

/-- **With nothing beside it**: from a belief even in every direction, the agent of `Keeps` is within `17 + 15 κ (1 + log N)` times of any agent, however little living shows, and with no term beside but how nearly the least is found. `κ`: how unevenly living shows the directions that it shows. -/
theorem within_a_log (M : Mind k H Y) (hY : 0 < Y) (hN : 0 < N) (hp : 0 < p) (hf : 0 < f) (hκ : 1 ≤ κ) (hd : 0 < Fintype.card k) (hJ : J.card ≠ 1) (hJ' : Jᶜ.card ≠ 1) (hq : ∀ i < a, ∀ j ∈ J, q i j = 0)
    (hs : ∀ y : k → ℝ, f * ∑ j ∈ Jᶜ, y j ^ 2 ≤ y ⬝ᵥ told_anyhow Y a q *ᵥ y) (hs' : ∀ y : k → ℝ, y ⬝ᵥ told_anyhow Y a q *ᵥ y ≤ κ * f * ∑ j ∈ Jᶜ, y j ^ 2)
    {η : ℕ → ℝ} (hη : ∀ n, 0 ≤ η n) {σ₀ : ℕ → H → k × Bool → k → ℝ} (h₀ : ∀ n, Measurable (σ₀ n)) (hK : Keeps M a q η σ₀) (hσ : ∀ n, Measurable (σ n)) {h : H} (hP : (M.C h)⁻¹ = p • 1) :
    ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ₀ N w h ≤ ENNReal.ofReal (17 + 15 * κ * (1 + Real.log N)) * (∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ N w h) + ENNReal.ofReal (∑ m ∈ range N, η m) := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast hN)
  set Λ := 1 + Real.log N with hΛ
  have Λ1 : 1 ≤ Λ := by linarith
  set V := ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ N w h with hV
  rcases eq_or_ne V ⊤ with hT | hT
  · rw [hT, ENNReal.mul_top (by simp; positivity)]; simp
  obtain ⟨v, v0, hv⟩ : ∃ v : ℝ, 0 ≤ v ∧ V = ENNReal.ofReal v := ⟨V.toReal, ENNReal.toReal_nonneg, (ENNReal.ofReal_toReal hT).symm⟩
  have form : ∀ y : k → ℝ, y ⬝ᵥ (M.C h)⁻¹ *ᵥ y = p * (y ⬝ᵥ y) := fun y => by rw [hP, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  have Ci : ∀ j, M.C h j j = 1 / p := fun j => by
    have h3 : M.C h = p⁻¹ • 1 := by
      rw [← nonsing_inv_nonsing_inv (M.C h) ((Matrix.isUnit_iff_isUnit_det _).1 (M.pos h).isUnit), hP]
      exact inv_eq_right_inv (by rw [smul_mul_smul_comm, one_mul, mul_inv_cancel₀ hp.ne', one_smul])
    rw [h3]; simp
  set d : ℝ := ((Fintype.card k : ℕ) : ℝ) with hdd
  have d0 : 0 < d := by rw [hdd]; exact_mod_cast hd
  have cJ : (J.card : ℝ) + Jᶜ.card = d := by rw [hdd]; exact_mod_cast Finset.card_add_card_compl J
  have F : d * ∑ j, M.C h j j = d * (d / p) := by simp only [Ci, sum_const, card_univ, nsmul_eq_mul]; rw [hdd]; ring
  have fl : ∀ {x : ℝ}, 0 ≤ x → ENNReal.ofReal x ≤ V → x ≤ v := fun {x} _ h => by rw [hv] at h; exact (ENNReal.ofReal_le_ofReal_iff v0).1 h
  have fi : d * (d / p) ≤ v := fl (by positivity) (by
    obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
    rw [hV, lose_is _ M (limbs_ways M hY).mtop hσ, ← F]
    exact (first_costs M hY h _).trans le_self_add)
  set n : ℝ := 2 * d * N with hn
  have n0 : 0 < n := by positivity
  set c₁ := min (Y * √n) (n / p) with hc₁
  set c₂ := min (Y * √n) (n / (p + N * (κ * f))) with hc₂
  have c10 : 0 ≤ c₁ := le_min (by positivity) (by positivity)
  have c20 : 0 ≤ c₂ := le_min (by positivity) (by positivity)
  have share : ∀ {S : Finset k} {c : ℝ}, 0 ≤ c → S.card ≠ 1 → (2 ≤ S.card → ((S.card : ℝ) - 1) / 5 * c ≤ v) → S.card * (3 / 2 * c) ≤ 15 * v := fun {S c} c0 h1 h2 => by
    rcases Nat.lt_or_ge S.card 2 with h3 | h3
    · have : S.card = 0 := by omega
      rw [this]; simp; exact v0
    · have h4 : (2 : ℝ) ≤ S.card := by exact_mod_cast h3
      have := h2 h3; nlinarith
  have f1 := share c10 hJ fun h2 => fl (mul_nonneg (by have : (2 : ℝ) ≤ J.card := by exact_mod_cast h2
                                                       linarith) c10) (limbs_floor (σ := σ) M hY hN hd hp h2 hq hσ fun y _ => (form y).le)
  have f2 := share c20 hJ' fun h2 => fl (mul_nonneg (by have : (2 : ℝ) ≤ Jᶜ.card := by exact_mod_cast h2
                                                        linarith) c20) (limbs_floor_shown (a := a) (q := q) (σ := σ) M hY hN hd hp (φ := κ * f) (by positivity) h2 (fun y _ => (hs' y).trans (mul_le_mul_of_nonneg_left (by
      simp only [dotProduct, ← sq]; exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => sq_nonneg _) (by positivity))) hσ fun y _ => (form y).le)
  set m₀ := min (3 / 2 * (Y * √n)) (n / (2 * p)) with hm₀
  have m1 : m₀ ≤ 3 / 2 * c₁ := by
    rw [hc₁, mul_min_of_nonneg _ _ (by norm_num : (0 : ℝ) ≤ 3 / 2)]
    refine min_le_min le_rfl ?_
    have e : n / (2 * p) = 1 / 2 * (n / p) := by field_simp
    rw [e]; have : 0 ≤ n / p := by positivity
    linarith
  set s := d * ∑ i ∈ range N, 1 / (p + i * f) with hsd
  have small : min s m₀ ≤ d / p + 3 / 2 * (κ * Λ * c₂) := by
    have kl : 1 ≤ κ * Λ := one_le_mul_of_one_le_of_one_le hκ Λ1
    have dp : 0 ≤ d / p := by positivity
    have up2 : c₂ ≤ κ * Λ * c₂ := le_mul_of_one_le_left c20 kl
    rcases le_total (Y * √n) (n / (p + N * (κ * f))) with h2 | h2
    · have e : c₂ = Y * √n := min_eq_left h2
      have : min s m₀ ≤ 3 / 2 * (Y * √n) := (min_le_right _ _).trans (min_le_left _ _)
      rw [← e] at this; linarith
    · have e : c₂ = n / (p + N * (κ * f)) := min_eq_right h2
      rcases le_total (N * (κ * f)) p with h3 | h3
      · have h4 : n / (2 * p) ≤ c₂ := by rw [e]; exact div_le_div_of_nonneg_left n0.le (by positivity) (by linarith)
        have := (min_le_right s m₀).trans ((min_le_right _ _).trans h4)
        linarith
      · have h4 : d / (κ * f) ≤ c₂ := by
          rw [e, div_le_div_iff₀ (by positivity) (by positivity), hn]; nlinarith
        have h5 : s ≤ d / p + κ * Λ * (d / (κ * f)) := by
          have := mul_le_mul_of_nonneg_left (shown_le hp hf hN) d0.le
          refine this.trans (le_of_eq ?_); rw [hΛ]; field_simp
        have h6 := mul_le_mul_of_nonneg_left h4 (show 0 ≤ κ * Λ by linarith)
        have := (min_le_left s m₀).trans h5
        have : 0 ≤ κ * Λ * c₂ := by positivity
        linarith
  have up : ∫⁻ w, M.bel h w * (limbs a q).lose M (crest a q) σ₀ N w h ≤ ENNReal.ofReal (d * (d / p) + J.card * m₀ + Jᶜ.card * min s m₀ + ∑ m ∈ range N, η m) := by
    rcases le_total s m₀ with h2 | h2
    · refine (limbs_loses M hY hN hd hp hf.le hη h₀ hK hs fun y => (form y).ge).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
      rw [F, min_eq_left h2, shown, hsd]; ring
    · refine (limbs_loses (J := univ) (f := 0) M hY hN hd hp le_rfl hη h₀ hK (fun y => by
        have := (hs y).trans' (mul_nonneg hf.le (sum_nonneg fun _ _ => sq_nonneg _)); simpa using this) fun y => (form y).ge).trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
      have e : shown (univ : Finset k) p 0 N = 0 := by simp [shown]
      rw [F, min_eq_right h2, e, card_univ]
      have e2 : d * m₀ = J.card * m₀ + Jᶜ.card * m₀ := by rw [← cJ]; ring
      change d * (d / p) + d * m₀ + 0 + _ = _
      linarith
  have h2 : d * (d / p) + J.card * m₀ + Jᶜ.card * min s m₀ ≤ (17 + 15 * κ * Λ) * v := by
    have a1 := mul_le_mul_of_nonneg_left m1 (Nat.cast_nonneg (α := ℝ) J.card)
    have a2 := mul_le_mul_of_nonneg_left small (Nat.cast_nonneg (α := ℝ) Jᶜ.card)
    have a0 := Nat.cast_nonneg (α := ℝ) J.card
    have a3 : (Jᶜ.card : ℝ) * (d / p) ≤ d * (d / p) := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    have a4 := mul_le_mul_of_nonneg_left f2 (show 0 ≤ κ * Λ by positivity)
    linarith
  rw [hv, ← ENNReal.ofReal_mul (by positivity)]
  exact up.trans ((ENNReal.ofReal_le_ofReal (add_le_add h2 le_rfl)).trans ENNReal.ofReal_add_le)
end Shown

end Checks
end KeepLiving
end Bamdp

#print axioms Bamdp.KeepLiving.Checks.floor_any
#print axioms Bamdp.KeepLiving.Checks.chain_floor
#print axioms Bamdp.KeepLiving.Checks.chain_ways
#print axioms Bamdp.KeepLiving.Checks.lines_are
#print axioms Bamdp.KeepLiving.Checks.chain_any
#print axioms Bamdp.KeepLiving.Checks.walk_costs
#print axioms Bamdp.KeepLiving.Checks.plan_course
#print axioms Bamdp.KeepLiving.Checks.list_price
#print axioms Bamdp.KeepLiving.Checks.held_too_long
#print axioms Bamdp.KeepLiving.Checks.shown_ge
#print axioms Bamdp.KeepLiving.Checks.limbs_floor_shown
#print axioms Bamdp.KeepLiving.Checks.within_a_log
