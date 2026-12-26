import BamdpOneLineCorners
import UntilWrongCornersByDirection

/-!
# A reading of `BamdpOneLineCorners`

**The bounds are beside anybody.** `least` is over asks out of a countable list. `over_all`: with the right list it is at most what ANY plan loses, measured or not. So `one_number_any` and `evenly_any`: the two bounds of the file, beside every plan of the model. `there_is`: where the asks looked at are a closed set and `0` is one (all asks; asks in proportion, `ray_closed`), `f` has bounded slopes and prices are above 0, an agent of the line exists.

**But they say something only for very long lives.** `by_counting`: any agent of the line loses at most `2 N` times what any plan does. With `W / B = 2` the bound of `one_number` is under that only from about `N = 8 * 10 ^ 7` (by hand, from the formula), and that of `evenly` with `d = 2`, `κ = 1` from about `2.5 * 10 ^ 9`.

**The lower side is nearly the square of the log.** `sips`: same body, start and line as `waits`, a rival whose first ask is `96 log z / z ^ 2` in place of one. The line, which exists, loses at least `z ^ 4 / (420 log z)` times as much, with `z ≤ log N ≤ z ^ 2`. `log_square`: so there are lives as long as you like where the factor is at least `(log N) ^ 2 / (420 log log N)`. The power is between two, but for a loglog, and three.

**Lists don't help there.** `lists_sit`: no list of asks, held to its end and then lived by the mean, is worth its price while `(k + E) * cert ≤ z ^ 2 / 4`. What the rival has is that it stops where the answer goes the wrong way.

**Not in Lean.** That `there_is` can be taken measurable in the record. That `κ` isn't needed where the best pay is a sum of one-number pays: the line then splits by direction (by hand). A start at the corner isn't settled: computed (go or stay, one known, price one; a grid, asks at some 50 to 150 times of a life), the line loses 1.6, 1.9, 2.1 and 2.5 times the least at `N` = 100, 1000, 10 000 and 40 000; from three widths off, 1.0, 1.0, 3.0 and 7.5.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal NNReal
namespace Bamdp
namespace OneLineCorners
namespace Checks
open BentBelief (law Plan mv)
open BentBelief.Checks (std)
open ByDirection

universe u
variable {ι : Type u} [Fintype ι] [DecidableEq ι] {f : (ι → ℝ) → ℝ}

/-! ### Any rival at all -/

/-- Asks a little larger than asked, out of a list. -/
def grid (ι : Type u) (ε : ℝ≥0) : Set (ι → ℝ≥0) := {q | ∀ i, q i ∈ insert 0 (Set.range fun k : ℤ => (1 + ε) ^ k)}

lemma grid_countable (ε : ℝ≥0) : (grid ι ε).Countable := by
  have : grid ι ε = Set.pi Set.univ fun _ => insert 0 (Set.range fun k : ℤ => (1 + ε) ^ k) := by ext q; simp [grid]
  rw [this]; exact Set.countable_univ_pi fun _ => (Set.countable_range _).insert _

lemma grid_near {ε : ℝ≥0} (hε : 0 < ε) (t : ι → ℝ≥0) : ∃ q ∈ grid ι ε, t ≤ q ∧ q ≤ (1 + ε) • t := by
  have one : ∀ x : ℝ≥0, ∃ y ∈ insert 0 (Set.range fun k : ℤ => (1 + ε) ^ k), x ≤ y ∧ y ≤ (1 + ε) * x := fun x => by
    rcases eq_or_ne x 0 with rfl | hx
    · exact ⟨0, by simp, le_rfl, by simp⟩
    · obtain ⟨k, h1, h2⟩ := exists_mem_Ioc_zpow (pos_iff_ne_zero.2 hx) (lt_add_of_pos_right 1 hε)
      refine ⟨(1 + ε) ^ (k + 1), Or.inr ⟨k + 1, rfl⟩, h2, ?_⟩
      rw [zpow_add₀ (by positivity), zpow_one, mul_comm]; gcongr
  choose q h1 h2 h3 using fun i => one (t i)
  exact ⟨q, h1, h2, h3⟩

lemma mv_more {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {t q : ι → ℝ≥0} (h : t ≤ q) : mv p t + mv (p + t) (q - t) = mv p q := by
  funext i
  have e : p i + t i + (q i - t i) = p i + q i := by rw [add_assoc, add_tsub_cancel_of_le (h i)]
  simp only [mv, Pi.add_apply, Pi.sub_apply, Pi.inv_apply]
  rw [e]
  exact tsub_add_tsub_cancel (inv_anti₀ (hp i) le_self_add) (inv_anti₀ (lt_of_lt_of_le (hp i) le_self_add) (by gcongr; exact h i))

/-- **The best over a list is the best over all**, but for a factor as near one as you like: any plan, its asks what they may be and measurable or not. -/
theorem over_all (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {ε : ℝ≥0} (hε : 0 < ε) :
    ∀ n (s : Plan ι n) m (p : ι → ℝ≥0), (∀ i, 0 < p i) → least f a (grid ι ε) n m p ≤ (1 + ε : ℝ≥0) * lose f a n s m p
  | 0, _, _, _, _ => by simp [least]
  | n + 1, s, m, p, hp => by
    obtain ⟨q, qA, h1, h2⟩ := grid_near hε s.1
    have pt : ∀ i, 0 < (p + s.1) i := fun i => lt_of_lt_of_le (hp i) le_self_add
    have c0 := cert_nonneg hc hi m p⁻¹
    refine (iInf₂_le q qA).trans ?_
    have e : p + q = p + s.1 + (q - s.1) := by rw [add_assoc, show s.1 + (q - s.1) = q from funext fun i => add_tsub_cancel_of_le (h1 i)]
    have h3 : ∫⁻ y, least f a (grid ι ε) n y (p + q) ∂law m (mv p q) ≤ ∫⁻ y, least f a (grid ι ε) n y (p + s.1) ∂law m (mv p s.1) := by
      rw [← mv_more hp h1, ← flow (least_meas hc hi (grid_countable ε) n (p + q)), e]
      exact lintegral_mono fun y => told_free hc hi ha (grid_countable ε) (q - s.1) n y (p + s.1) pt
    rw [lose, mul_add]
    refine add_le_add ?_ (h3.trans ?_)
    · rw [← ENNReal.ofReal_coe_nnreal]
      refine (ENNReal.ofReal_le_ofReal ?_).trans (ENNReal.ofReal_mul (p := ((1 + ε : ℝ≥0) : ℝ)) (q := ∑ i, a i * (s.1 i : ℝ) + cert f m p⁻¹) (1 + ε).2).le
      have h4 : ∑ i, a i * (q i : ℝ) ≤ (1 + ε : ℝ≥0) * ∑ i, a i * (s.1 i : ℝ) := by
        rw [mul_sum]; refine sum_le_sum fun i _ => ?_
        calc a i * (q i : ℝ) ≤ a i * ((1 + ε : ℝ≥0) * (s.1 i : ℝ)) := mul_le_mul_of_nonneg_left (by exact_mod_cast h2 i) (ha i)
          _ = _ := by ring
      have h5 : cert f m p⁻¹ ≤ (1 + ε : ℝ≥0) * cert f m p⁻¹ := le_mul_of_one_le_left c0 (by push_cast; linarith [ε.2])
      linarith
    · rw [← lintegral_const_mul' _ _ ENNReal.coe_ne_top]
      exact lintegral_mono fun y => over_all hc hi ha hε n (s.2 y) y _ pt

lemma past {x y : ℝ≥0∞} {C : ℝ≥0∞} (h : ∀ ε : ℝ≥0, 0 < ε → x ≤ C * ((1 + ε : ℝ≥0) * y)) (hC : C ≠ ⊤) : x ≤ C * y := by
  rcases eq_or_ne y ⊤ with rfl | hy
  · rcases eq_or_ne C 0 with rfl | h0
    · simpa using h 1 one_pos
    · rw [ENNReal.mul_top h0]; exact le_top
  · have h1 : Tendsto (fun ε : ℝ≥0 => C * (((1 + ε : ℝ≥0) : ℝ≥0∞) * y)) (𝓝[>] 0) (𝓝 (C * (((1 + 0 : ℝ≥0) : ℝ≥0∞) * y))) := by
      refine tendsto_nhdsWithin_of_tendsto_nhds (ENNReal.Tendsto.const_mul (ENNReal.Tendsto.mul_const ?_ (Or.inr hy)) (Or.inr hC))
      exact ENNReal.tendsto_coe.2 (tendsto_const_nhds.add tendsto_id)
    have h2 := ge_of_tendsto h1 (eventually_mem_nhdsWithin.mono fun ε he => h ε he)
    simpa using h2

/-- **`one_number` beside every rival.** -/
theorem one_number_any [Unique ι] (hc : ConvexOn ℝ Set.univ f) {l : ℝ} (l0 : 0 < l) (hl : ∀ y z, |f y - f z| ≤ ∑ i, l * |y i - z i|) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {N : ℕ}
    (s s' : Plan ι N) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (hs : Line f a (fun _ => Set.univ) N 0 s m p) :
    lose f a N s m p ≤ ENNReal.ofReal (4 * (1 + 384 * reach 1 N (2 * l / √(p default)) (a default * p default) ^ 2 * (1 + Real.log N))) * lose f a N s' m p :=
  past (fun ε he => (one_number hc l0 hl ha (grid_countable ε) s m hp hs).trans (mul_le_mul_right (over_all hc (keys_finite hc hl fun _ => l0.le) (fun i => (ha i).le) he N s' m p hp) _)) ENNReal.ofReal_ne_top

theorem evenly_any [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) {l : ι → ℝ} (l0 : ∀ i, 0 < l i) (hl : ∀ y z, |f y - f z| ≤ ∑ i, l i * |y i - z i|) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {N : ℕ}
    (s s' : Plan ι N) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {κ B : ℝ} (hκ : ∀ i j, a i * p i ≤ κ * (a j * p j)) (B0 : 0 < B) (hB : ∀ i, B ≤ a i * p i) (hs : Line f a (fun q => {t | ∃ K : ℝ≥0, t = K • q}) N 0 s m p) :
    lose f a N s m p ≤ ENNReal.ofReal (4 * (1 + 96 * Fintype.card ι * (Fintype.card ι + 1) ^ 2 * κ * reach (Fintype.card ι) N (∑ j, l j * (2 / √(p j))) B ^ 2 * (1 + Real.log N))) * lose f a N s' m p :=
  past (fun ε he => (evenly hc l0 hl ha (grid_countable ε) s m hp hκ B0 hB hs).trans (mul_le_mul_right (over_all hc (keys_finite hc hl fun i => (l0 i).le) (fun i => (ha i).le) he N s' m p hp) _)) ENNReal.ofReal_ne_top

/-- **By counting alone** the line is within `2 N` of any other. `one_number` says something only where its own factor is less. -/
theorem by_counting (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {O : (ι → ℝ≥0) → Set (ι → ℝ≥0)} (h0 : ∀ q, 0 ∈ O q) {N : ℕ} (s s' : Plan ι N) (m) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (hs : Line f a O N 0 s m p) :
    lose f a N s m p ≤ 2 * N * lose f a N s' m p := by
  have h1 : ∀ n (s : Plan ι n) m (p : ι → ℝ≥0), (∀ i, 0 < p i) → lacks f n s m p ≤ n * ENNReal.ofReal (cert f m p⁻¹) := by
    intro n
    induction n with
    | zero => intro s m p _; simp [lacks]
    | succ n ih =>
      intro s m p hp
      have h2 : ∫⁻ y, lacks f n (s.2 y) y (p + s.1) ∂law m (mv p s.1) ≤ n * ENNReal.ofReal (cert f m p⁻¹) := by
        refine (lintegral_mono fun y => ih (s.2 y) y (p + s.1) fun i => lt_of_lt_of_le (hp i) le_self_add).trans ?_
        rw [lintegral_const_mul' _ _ (by simp)]
        refine mul_le_mul_right ?_ _
        have := cert_told hc hi m (mv p s.1) (p + s.1)⁻¹
        rwa [mv_back hp] at this
      rw [lacks]; push_cast; rw [add_mul, one_mul, add_comm]; exact add_le_add h2 le_rfl
  have h2 := twice hc hi ha h0 N 0 s m p hs
  rw [Nat.cast_zero, zero_mul, zero_add] at h2
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp [lose]
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
  have h3 : ENNReal.ofReal (cert f m p⁻¹) ≤ lose f a (n + 1) s' m p := by
    refine le_trans (ENNReal.ofReal_le_ofReal ?_) le_self_add
    exact le_add_of_nonneg_left (sum_nonneg fun i _ => mul_nonneg (ha i) (s'.1 i).2)
  calc _ ≤ 2 * (((n + 1 : ℕ) : ℝ≥0∞) * ENNReal.ofReal (cert f m p⁻¹)) := h2.trans (mul_le_mul_right (h1 _ s m p hp) _)
    _ ≤ 2 * (((n + 1 : ℕ) : ℝ≥0∞) * lose f a (n + 1) s' m p) := by gcongr
    _ = _ := by ring

/-! ### There is such an agent -/

lemma hope_std (hc : ConvexOn ℝ Set.univ f) (m : ι → ℝ) (w : ι → ℝ≥0) : hope f m w = ∫ z, f (m + (fun i => √(w i : ℝ)) * z) ∂std ι := by
  rw [hope, ByDirection.Checks.law_std, integral_map (by fun_prop) (cont hc).aestronglyMeasurable]

lemma hope_cont (hc : ConvexOn ℝ Set.univ f) {l : ι → ℝ} (l0 : ∀ i, 0 ≤ l i) (hl : ∀ y z, |f y - f z| ≤ ∑ i, l i * |y i - z i|) (m : ι → ℝ) : Continuous fun w : ι → ℝ≥0 => hope f m w := by
  have ii : ∀ i, Integrable (fun z : ι → ℝ => |z i|) (std ι) := fun i => by
    have := integrable_comp_eval (μ := fun _ : ι => gaussianReal 0 1) (i := i) (f := fun x => |x|) (Adapting.int_id 0 1).abs
    exact this
  have fi : ∀ w : ι → ℝ≥0, Integrable (fun z => f (m + (fun i => √(w i : ℝ)) * z)) (std ι) := fun w => by
    have := keys_finite hc hl l0 m w
    rwa [ByDirection.Checks.law_std, integrable_map_measure (cont hc).aestronglyMeasurable (by fun_prop)] at this
  have near : ∀ w w' : ι → ℝ≥0, dist (hope f m w) (hope f m w') ≤ ∑ i, l i * |√(w i : ℝ) - √(w' i : ℝ)| * ∫ z, |z i| ∂std ι := fun w w' => by
    rw [hope_std hc, hope_std hc, Real.dist_eq, ← integral_sub (fi w) (fi w')]
    simp only [← integral_const_mul]
    rw [← integral_finsetSum _ fun i _ => (ii i).const_mul _]
    refine (abs_integral_le_integral_abs).trans (integral_mono ((fi w).sub (fi w')).abs (integrable_finsetSum _ fun i _ => (ii i).const_mul _) fun z => (hl _ _).trans (le_of_eq (sum_congr rfl fun i _ => ?_)))
    simp only [Pi.add_apply, Pi.mul_apply]
    rw [show m i + √(w i : ℝ) * z i - (m i + √(w' i : ℝ) * z i) = (√(w i : ℝ) - √(w' i : ℝ)) * z i by ring, abs_mul]; ring
  refine continuous_iff_continuousAt.2 fun w' => tendsto_iff_dist_tendsto_zero.2 ?_
  have c : Continuous fun w : ι → ℝ≥0 => ∑ i, l i * |√(w i : ℝ) - √(w' i : ℝ)| * ∫ z, |z i| ∂std ι := by fun_prop
  have h0 := c.tendsto w'
  simp only [sub_self, abs_zero, mul_zero, zero_mul, sum_const_zero] at h0
  exact squeeze_zero (fun _ => dist_nonneg) (fun w => near w w') h0

/-- A best ask, out of any closed set of them that holds none at all. -/
lemma best_ask (hc : ConvexOn ℝ Set.univ f) {l : ι → ℝ} (l0 : ∀ i, 0 ≤ l i) (hl : ∀ y z, |f y - f z| ≤ ∑ i, l i * |y i - z i|) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {S : Set (ι → ℝ≥0)} (hS : IsClosed S) (h0 : 0 ∈ S) (E : ℕ) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) :
    ∃ s ∈ S, ∀ t ∈ S, ∑ i, a i * (s i : ℝ) + E * after f m p s ≤ ∑ i, a i * (t i : ℝ) + E * after f m p t := by
  have hi := keys_finite hc hl l0
  have mc : Continuous fun t : ι → ℝ≥0 => mv p t := by
    unfold mv
    refine continuous_pi fun i => ?_
    simp only [Pi.sub_apply, Pi.inv_apply, Pi.add_apply]
    exact continuous_const.sub ((continuous_const.add (continuous_apply i)).inv₀ fun t => (lt_of_lt_of_le (hp i) le_self_add).ne')
  have cc : Continuous fun t : ι → ℝ≥0 => ∑ i, a i * (t i : ℝ) + E * after f m p t := by
    simp only [after_is hc hi m hp]
    have := (hope_cont hc l0 hl m).comp mc
    simp only [Function.comp_def] at this
    fun_prop
  set b : ι → ℝ≥0 := fun i => (E * cert f m p⁻¹ / a i).toNNReal with hb
  have cp : IsCompact (Set.Icc 0 b ∩ S) := isCompact_Icc.inter_right hS
  obtain ⟨s, sm, hs⟩ := cp.exists_isMinOn ⟨0, ⟨le_rfl, fun _ => zero_le⟩, h0⟩ cc.continuousOn
  refine ⟨s, sm.2, fun t ht => ?_⟩
  by_cases h : t ≤ b
  · exact hs ⟨⟨fun _ => zero_le, h⟩, ht⟩
  · have h1 := hs (show (0 : ι → ℝ≥0) ∈ Set.Icc 0 b ∩ S from ⟨⟨le_rfl, fun _ => zero_le⟩, h0⟩)
    simp only [Set.mem_ofPred_eq, Pi.zero_apply, NNReal.coe_zero, mul_zero, sum_const_zero, zero_add, after_none] at h1
    refine h1.trans ?_
    obtain ⟨i, hi'⟩ : ∃ i, b i < t i := by simpa [Pi.le_def] using h
    have h2 : E * cert f m p⁻¹ / a i < t i := lt_of_le_of_lt (Real.le_coe_toNNReal _) (by exact_mod_cast hi')
    rw [div_lt_iff₀ (ha i)] at h2
    have h3 : a i * (t i : ℝ) ≤ ∑ i, a i * (t i : ℝ) := single_le_sum (f := fun i => a i * (t i : ℝ)) (fun j _ => mul_nonneg (ha j).le (t j).2) (mem_univ i)
    have h4 := mul_nonneg (Nat.cast_nonneg (α := ℝ) E) (after_nonneg hc hi m p t)
    linarith

/-- **The agent of the line is there**, from every record, for asks out of any closed sets. -/
theorem there_is (hc : ConvexOn ℝ Set.univ f) {l : ι → ℝ} (l0 : ∀ i, 0 ≤ l i) (hl : ∀ y z, |f y - f z| ≤ ∑ i, l i * |y i - z i|) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {O : (ι → ℝ≥0) → Set (ι → ℝ≥0)} (hO : ∀ q, (∀ i, 0 < q i) → IsClosed (O q)) (h0 : ∀ q, 0 ∈ O q) :
    ∀ n e m (p : ι → ℝ≥0), (∀ i, 0 < p i) → ∃ s : Plan ι n, Line f a O n e s m p
  | 0, _, _, _, _ => ⟨PUnit.unit, trivial⟩
  | n + 1, e, m, p, hp => by
    obtain ⟨s, h1, h2⟩ := best_ask hc l0 hl ha (hO p hp) (h0 p) (e + 1) m hp
    choose F hF using fun y => there_is hc l0 hl ha hO h0 n (e + 1) y (p + s) fun i => lt_of_lt_of_le (hp i) le_self_add
    exact ⟨(s, F), h1, h2, .of_forall hF⟩

/-- The asks of `evenly` are such sets. -/
lemma ray_closed [Nonempty ι] {q : ι → ℝ≥0} (hq : ∀ i, 0 < q i) : IsClosed {t : ι → ℝ≥0 | ∃ K : ℝ≥0, t = K • q} := by
  obtain ⟨j⟩ := ‹Nonempty ι›
  have e : {t : ι → ℝ≥0 | ∃ K : ℝ≥0, t = K • q} = {t | ∀ i, t i * q j = t j * q i} := by
    ext t; constructor
    · rintro ⟨K, rfl⟩ i; simp only [Pi.smul_apply, smul_eq_mul]; ring
    · intro h
      refine ⟨t j / q j, funext fun i => ?_⟩
      have := h i; have := (hq j).ne'
      simp only [Pi.smul_apply, smul_eq_mul]; field_simp; exact h i
  rw [e]
  simp only [Set.ofPred_forall]
  exact isClosed_iInter fun i => isClosed_eq (by fun_prop) (by fun_prop)

/-! ### Off the corner: no list of asks is worth its price either -/

lemma hope_mono (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) {w v : ι → ℝ≥0} (h : w ≤ v) : hope f m w ≤ hope f m v := by
  obtain ⟨i, e⟩ := hope_twice hc hi m w (v - w)
  rw [show w + (v - w) = v from funext fun i => add_tsub_cancel_of_le (h i)] at e
  rw [← e]; exact integral_mono (hi _ _) i fun x => by have := cert_nonneg hc hi x (v - w); simp only [cert] at this; linarith

lemma after_anti (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {t t' : ι → ℝ≥0} (h : t ≤ t') : after f m p t' ≤ after f m p t := by
  rw [after_is hc hi m hp, after_is hc hi m hp]
  have : mv p t ≤ mv p t' := fun i => tsub_le_tsub_left (inv_anti₀ (lt_of_lt_of_le (hp i) le_self_add) (add_le_add le_rfl (h i))) _
  linarith [hope_mono hc hi m this]

/-- **No list of asks, held to its end and then `E` episodes by the mean, is worth its price** while `(k + E) · cert` is under `z ^ 2 / 4`. So agents that hold the best list, of any length, sit where the line sits. What the rival has over them is that it stops where the answer goes the wrong way. -/
theorem lists_sit {z : ℝ} (hz : 1 ≤ z) (k E : ℕ) (u : ℕ → Unit → ℝ≥0) (hE : (k + E : ℕ) * ∫ x, max x 0 ∂gaussianReal (-z) 1 ≤ z ^ 2 / 4) (h : ∑ j ∈ range k, u j ≠ 0) :
    (k + E : ℕ) * cert go (off z) (1 : Unit → ℝ≥0)⁻¹ < ∑ j ∈ range k, ((u j () : ℝ) + after go (off z) 1 (∑ i ∈ range j, u i)) + E * after go (off z) 1 (∑ i ∈ range k, u i) := by
  refine (sit hz hE _ h).trans_le ?_
  have h1 : ∑ j ∈ range k, ((u j () : ℝ) + after go (off z) 1 (∑ i ∈ range k, u i)) ≤ ∑ j ∈ range k, ((u j () : ℝ) + after go (off z) 1 (∑ i ∈ range j, u i)) := sum_le_sum fun j hj =>
    add_le_add le_rfl (after_anti go_convex go_fin _ (fun _ => one_pos) (sum_le_sum_of_subset (range_subset_range.2 (mem_range.1 hj).le)))
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul] at h1
  rw [Finset.sum_apply]; push_cast; linarith

/-! ### The rival sips less -/

/-- What isn't known with the mean `z` widths off, but for a constant. -/
lemma some_more {z : ℝ} (hz : 1 ≤ z) : Real.exp (-(z ^ 2 / 2)) / (96 * z ^ 2) ≤ ∫ x, max x 0 ∂gaussianReal (-z) 1 := by
  have z0 : 0 < z := by linarith
  set I : Set ℝ := Set.Icc (1 / (2 * z)) (1 / z) with hI
  set b : ℝ := 1 / 24 * Real.exp (-(z ^ 2 / 2)) with hb
  have b0 : 0 < b := by positivity
  have dens : ∀ x ∈ I, b ≤ gaussianPDFReal (-z) 1 x := fun x hx => by
    have s3 : 1 / 3 ≤ (√(2 * Real.pi * ((1 : ℝ≥0) : ℝ)))⁻¹ := by
      rw [one_div]; refine inv_anti₀ (Real.sqrt_pos.2 (by positivity)) ?_
      rw [Real.sqrt_le_left (by norm_num), NNReal.coe_one]; linarith [Real.pi_lt_d2]
    have e2 : 1 / 8 ≤ Real.exp (-2) := by
      rw [Real.exp_neg, one_div]; refine inv_anti₀ (Real.exp_pos _) ?_
      have : Real.exp 2 = Real.exp 1 ^ 2 := by rw [← Real.exp_natCast_mul]; norm_num
      rw [this]; nlinarith [BentBelief.Checks.e_up, Real.exp_pos (1 : ℝ)]
    have x0 : 0 < x := lt_of_lt_of_le (by positivity) hx.1
    have xz : x * z ≤ 1 := by have := mul_le_mul_of_nonneg_right hx.2 z0.le; rwa [one_div, inv_mul_cancel₀ z0.ne'] at this
    have x1 : x ≤ 1 := by nlinarith
    rw [gaussianPDFReal]
    calc b = 1 / 3 * (1 / 8 * Real.exp (-(z ^ 2 / 2))) := by rw [hb]; ring
      _ ≤ 1 / 3 * (Real.exp (-2) * Real.exp (-(z ^ 2 / 2))) := by gcongr
      _ ≤ (√(2 * Real.pi * ((1 : ℝ≥0) : ℝ)))⁻¹ * Real.exp (-(x - -z) ^ 2 / (2 * ((1 : ℝ≥0) : ℝ))) := by
        rw [← Real.exp_add]; gcongr
        rw [NNReal.coe_one]; nlinarith
  have vol : ENNReal.ofReal (b * (1 / (2 * z))) ≤ gaussianReal (-z) 1 I := by
    rw [gaussianReal_apply _ one_ne_zero]
    calc ENNReal.ofReal (b * (1 / (2 * z))) = ∫⁻ _ in I, ENNReal.ofReal b := by
          rw [setLIntegral_const, hI, Real.volume_Icc, ← ENNReal.ofReal_mul b0.le]; congr 2; field_simp; ring
      _ ≤ _ := setLIntegral_mono' measurableSet_Icc fun x hx => ENNReal.ofReal_le_ofReal (dens x hx)
  have vr : b * (1 / (2 * z)) ≤ (gaussianReal (-z) 1).real I := (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).1 vol
  calc Real.exp (-(z ^ 2 / 2)) / (96 * z ^ 2) = 1 / (2 * z) * (b * (1 / (2 * z))) := by rw [hb]; field_simp; ring
    _ ≤ 1 / (2 * z) * (gaussianReal (-z) 1).real I := by gcongr
    _ = ∫ x, I.indicator (fun _ => 1 / (2 * z)) x ∂gaussianReal (-z) 1 := by rw [integral_indicator_const _ measurableSet_Icc, smul_eq_mul, mul_comm]
    _ ≤ _ := integral_mono ((integrable_const _).indicator measurableSet_Icc) (int_max _ _) fun x => by
        by_cases hx : x ∈ I
        · rw [Set.indicator_of_mem hx]; exact hx.1.trans (le_max_left _ _)
        · rw [Set.indicator_of_notMem hx]; exact le_max_right _ _

/-- How far the mean moves when `t` is told and one was. -/
lemma moved {t : ℝ≥0} (ht : 0 < t) : mv (1 : Unit → ℝ≥0) (fun _ => t) () = ((1 + t : ℝ) / t).toNNReal⁻¹ := by
  have t0 : (0 : ℝ) < t := by exact_mod_cast ht
  refine inv_real (by positivity) ?_
  simp only [mv, Pi.sub_apply, Pi.inv_apply, Pi.add_apply, Pi.one_apply, inv_one]
  rw [NNReal.coe_sub (inv_le_one_of_one_le₀ (le_add_of_nonneg_right zero_le))]; push_cast; field_simp; ring

/-- **What a rival misses that stops where the answer didn't come nearer**: little of what isn't known. -/
lemma missed {z : ℝ} (hz : 0 < z) {t : ℝ≥0} (ht : 0 < t) {θ : ℝ} (hθ : θ = z - z * t / (2 * (1 + t))) (θ0 : 0 ≤ θ) :
    ∫⁻ y, ({y : Unit → ℝ | y () < -θ}).indicator (fun y => ENNReal.ofReal (cert go y (1 + fun _ => t : Unit → ℝ≥0)⁻¹)) y ∂law (off z) (mv 1 fun _ => t) ≤ ENNReal.ofReal (Real.exp (-(z ^ 2 / 2)) * Real.exp (-(z ^ 2 * t / 8))) := by
  have t0 : (0 : ℝ) < t := by exact_mod_cast ht
  set s : ℝ := 1 + t with hs
  have s1 : 1 ≤ s := by rw [hs]; linarith
  have s0 : 0 < s := by linarith
  set q : ℝ := s / t with hq
  set q' : ℝ := s ^ 2 / t with hq'
  have q0 : 0 < q := by positivity
  have q0' : 0 < q' := by positivity
  have nz : q.toNNReal⁻¹ ≠ 0 := inv_ne_zero (Real.toNNReal_pos.2 q0).ne'
  have nz' : q'.toNNReal⁻¹ ≠ 0 := inv_ne_zero (Real.toNNReal_pos.2 q0').ne'
  set G : ℝ → ℝ≥0∞ := fun x => (Set.Iio (-θ)).indicator (fun x => ENNReal.ofReal (Real.exp (-(s * (x ^ 2 / 2))))) x with hG
  have Gm : Measurable G := (by fun_prop : Measurable fun x : ℝ => ENNReal.ofReal (Real.exp (-(s * (x ^ 2 / 2))))).indicator measurableSet_Iio
  have h1 : ∀ y : Unit → ℝ, ({y : Unit → ℝ | y () < -θ}).indicator (fun y => ENNReal.ofReal (cert go y (1 + fun _ => t : Unit → ℝ≥0)⁻¹)) y ≤ G (y ()) := fun y => by
    by_cases h : y () < -θ
    · rw [Set.indicator_of_mem (show y ∈ {y : Unit → ℝ | y () < -θ} from h), hG]
      simp only [Set.indicator_of_mem (show y () ∈ Set.Iio (-θ) from h)]
      refine ENNReal.ofReal_le_ofReal ?_
      rw [go_cert (by linarith)]
      have := far_little (d := -y ()) (by linarith) (q := s) s1
      rw [neg_neg, neg_sq] at this
      refine (le_of_eq ?_).trans this
      congr 2
      simp only [Pi.inv_apply, Pi.add_apply, Pi.one_apply]
      congr 1; apply NNReal.coe_injective; rw [Real.coe_toNNReal _ s0.le]; simp [hs]
    · rw [Set.indicator_of_notMem (show y ∉ {y : Unit → ℝ | y () < -θ} from h)]; exact zero_le
  have h2 : ∫⁻ y, G (y ()) ∂law (off z) (mv 1 fun _ => t) = ∫⁻ x, G x ∂gaussianReal (-z) q.toNNReal⁻¹ := by
    have mp := measurePreserving_eval (fun i => gaussianReal (off z i) (mv (1 : Unit → ℝ≥0) (fun _ => t) i)) ()
    rw [moved ht] at mp
    exact mp.lintegral_comp Gm
  have h3 : ∫⁻ x, G x ∂gaussianReal (-z) q.toNNReal⁻¹ ≤ ENNReal.ofReal (Real.exp (-(z ^ 2 / 2))) * gaussianReal (-(z / s)) q'.toNNReal⁻¹ (Set.Iio (-θ)) := by
    rw [gaussianReal_of_var_ne_zero _ nz, lintegral_withDensity_eq_lintegral_mul _ (measurable_gaussianPDF _ _) Gm, gaussianReal_apply _ nz', ← lintegral_const_mul _ (measurable_gaussianPDF _ _), ← lintegral_indicator measurableSet_Iio]
    refine lintegral_mono fun x => ?_
    simp only [Pi.mul_apply, hG]
    by_cases h : x ∈ Set.Iio (-θ)
    · rw [Set.indicator_of_mem h, Set.indicator_of_mem h, gaussianPDF, gaussianPDF, ← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _), ← ENNReal.ofReal_mul (Real.exp_pos _).le]
      refine ENNReal.ofReal_le_ofReal ?_
      rw [pdf_is _ q0, pdf_is _ q0', mul_assoc, ← Real.exp_add, mul_left_comm, ← Real.exp_add]
      have e : -(q * ((x - -z) ^ 2 / 2)) + -(s * (x ^ 2 / 2)) = -(z ^ 2 / 2) + -(q' * ((x - -(z / s)) ^ 2 / 2)) := by
        rw [hq, hq']; have : (t : ℝ) = s - 1 := by rw [hs]; ring
        have ts : s - 1 ≠ 0 := by rw [← this]; exact t0.ne'
        rw [this]; field_simp; ring
      rw [e]
      gcongr
      rw [hq, hq']; gcongr; nlinarith
    · rw [Set.indicator_of_notMem h, mul_zero]; exact zero_le
  have h4 : gaussianReal (-(z / s)) q'.toNNReal⁻¹ (Set.Iio (-θ)) ≤ ENNReal.ofReal (Real.exp (-(z ^ 2 * t / 8))) := by
    have e : gaussianReal (-(z / s)) q'.toNNReal⁻¹ = (gaussianReal 0 q'.toNNReal⁻¹).map (fun x => -(z / s) - x) := by
      rw [show (fun x : ℝ => -(z / s) - x) = (fun x => -(z / s) + x) ∘ fun x => -x from funext fun x => by simp [sub_eq_add_neg], ← Measure.map_map (by fun_prop) (by fun_prop), gaussianReal_map_neg, gaussianReal_map_const_add]; simp
    have g0 : θ - z / s = z * t / (2 * s) := by
      have : (t : ℝ) = s - 1 := by rw [hs]; ring
      rw [hθ, this]; field_simp; ring
    have sub : (fun x : ℝ => -(z / s) - x) ⁻¹' Set.Iio (-θ) ⊆ Set.Ici (z * t / (2 * s)) := fun x hx => by
      simp only [Set.mem_preimage, Set.mem_Iio, Set.mem_Ici] at hx ⊢; linarith
    rw [e, Measure.map_apply (by fun_prop) measurableSet_Iio]
    refine (measure_mono sub).trans ((BentBelief.tail_up nz' (by positivity)).trans (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (le_of_eq ?_))))
    rw [NNReal.coe_inv, Real.coe_toNNReal _ q0'.le, hq']; field_simp; ring
  refine (lintegral_mono h1).trans (h2.le.trans (h3.trans ?_))
  rw [ENNReal.ofReal_mul (Real.exp_pos _).le]; exact mul_le_mul_right h4 _

lemma alarm {z : ℝ} (hz : 0 < z) {t : ℝ≥0} (ht : 0 < t) {θ : ℝ} (hθ : θ = z - z * t / (2 * (1 + t))) :
    law (off z) (mv 1 fun _ => t) {y | -θ ≤ y ()} ≤ ENNReal.ofReal (Real.exp (-(z ^ 2 * t / (8 * (1 + t))))) := by
  have t0 : (0 : ℝ) < t := by exact_mod_cast ht
  have q0 : (0 : ℝ) < (1 + t) / t := by positivity
  have nz : ((1 + t : ℝ) / t).toNNReal⁻¹ ≠ 0 := inv_ne_zero (Real.toNNReal_pos.2 q0).ne'
  have mp := (measurePreserving_eval (fun i => gaussianReal (off z i) (mv (1 : Unit → ℝ≥0) (fun _ => t) i)) ()).measure_preimage (s := Set.Ici (-θ)) measurableSet_Ici.nullMeasurableSet
  have e : law (off z) (mv 1 fun _ => t) {y | -θ ≤ y ()} = gaussianReal 0 ((1 + t : ℝ) / t).toNNReal⁻¹ (Set.Ici (z * t / (2 * (1 + t)))) := by
    rw [law, show {y : Unit → ℝ | -θ ≤ y ()} = Function.eval () ⁻¹' Set.Ici (-θ) from rfl, mp, moved ht]
    have : gaussianReal (-z) ((1 + t : ℝ) / t).toNNReal⁻¹ = (gaussianReal 0 ((1 + t : ℝ) / t).toNNReal⁻¹).map (fun x => -z + x) := by rw [gaussianReal_map_const_add]; simp
    rw [off, this, Measure.map_apply (by fun_prop) measurableSet_Ici]; congr 1; ext x; simp only [Set.mem_Ici, Set.mem_preimage]; constructor <;> intro h <;> linarith
  rw [e]
  refine (BentBelief.tail_up nz (by positivity)).trans (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (le_of_eq ?_)))
  rw [NNReal.coe_inv, Real.coe_toNNReal _ q0.le]; field_simp; ring

/-- The rival: a sip of `t`; then `T` only where the answer came half as near as it would were the number at the corner; then none. -/
noncomputable def sipper (θ : ℝ) (t T : ℝ≥0) (n : ℕ) : Plan Unit (n + 2) := (fun _ => t, fun y => ((if -θ ≤ y () then fun _ => T else 0), fun _ => none n))

lemma sipper_loses {z : ℝ} (hz : 0 < z) {t : ℝ≥0} (ht : 0 < t) {θ : ℝ} (hθ : θ = z - z * t / (2 * (1 + t))) (θ0 : 0 ≤ θ) (T : ℝ≥0) (n : ℕ) :
    lose go 1 (n + 2) (sipper θ t T n) (off z) 1 ≤ ENNReal.ofReal (t + 2 * Real.exp (-(z ^ 2 / 2)) + T * Real.exp (-(z ^ 2 * t / (8 * (1 + t)))) + n * (Real.exp (-(z ^ 2 / 2)) * Real.exp (-(z ^ 2 * t / 8))) + n * ((1 + (t + T) : ℝ)⁻¹ * Real.exp (-(z ^ 2 / 2)))) := by
  have c0 : cert go (off z) (1 : Unit → ℝ≥0)⁻¹ ≤ Real.exp (-(z ^ 2 / 2)) := by
    rw [go_cert (by simp [off, hz.le])]; have := far_little hz.le (q := 1) le_rfl; simpa [off] using this
  set P : Unit → ℝ≥0 := 1 + fun _ => t with hP
  have P0 : ∀ i, 0 < P i := fun i => by simp only [hP, Pi.add_apply, Pi.one_apply]; positivity
  have at1 : after go (off z) 1 (fun _ => t) ≤ Real.exp (-(z ^ 2 / 2)) := by
    refine le_trans ?_ c0
    have := cert_nonneg go_convex go_fin (off z) (mv 1 fun _ => t)
    rw [after_is go_convex go_fin _ (fun _ => by simp)]; simp only [cert] at this ⊢; linarith
  set near : Set (Unit → ℝ) := {y | -θ ≤ y ()} with hnear
  set far : Set (Unit → ℝ) := {y | y () < -θ} with hfar
  have nm : MeasurableSet near := measurableSet_le measurable_const (measurable_pi_apply ())
  have fm : MeasurableSet far := measurableSet_lt (measurable_pi_apply ()) measurable_const
  have m1 : Measurable fun y : Unit → ℝ => ENNReal.ofReal (cert go y P⁻¹) := cert_meas go_convex go_fin _
  have point : ∀ y : Unit → ℝ, lose go 1 (n + 1) ((sipper θ t T n).2 y) y P ≤
      near.indicator (fun _ => (T : ℝ≥0∞)) y + ENNReal.ofReal (cert go y P⁻¹) + (n * far.indicator (fun y => ENNReal.ofReal (cert go y P⁻¹)) y + n * ∫⁻ x, ENNReal.ofReal (cert go x (P + fun _ => T : Unit → ℝ≥0)⁻¹) ∂law y (mv P fun _ => T)) := by
    intro y
    have cy := cert_nonneg go_convex go_fin y P⁻¹
    by_cases h : -θ ≤ y ()
    · have hh : y ∈ near := h
      simp only [sipper, lose, ite_eq_left h, none_loses]
      rw [Set.indicator_of_mem hh, lintegral_const_mul' _ _ (by simp), ENNReal.ofReal_add (sum_nonneg fun i _ => by simp) cy]
      gcongr
      · simp
      · exact le_add_self
    · have hh : y ∉ near := h
      have hf : y ∈ far := not_le.1 h
      have hs : ((sipper θ t T n).2 y).1 = 0 := by simp only [sipper, ite_eq_right h]
      rw [asks_none _ _ hs, Set.indicator_of_notMem hh, Set.indicator_of_mem hf, zero_add]
      simp only [sipper, none_loses]
      gcongr
      exact le_self_add
  have tower : ∫⁻ y, ∫⁻ x, ENNReal.ofReal (cert go x (P + fun _ => T : Unit → ℝ≥0)⁻¹) ∂law y (mv P fun _ => T) ∂law (off z) (mv 1 fun _ => t) = ENNReal.ofReal (after go (off z) 1 (fun _ => t + T)) := by
    rw [flow (cert_meas go_convex go_fin _), ← after_lint go_convex go_fin]
    have a : (P + fun _ => T : Unit → ℝ≥0) = 1 + fun _ => t + T := by rw [hP, add_assoc]; rfl
    have b : mv (1 : Unit → ℝ≥0) (fun _ => t) + mv P (fun _ => T) = mv 1 (fun _ => t + T) := by
      have := mv_more (p := (1 : Unit → ℝ≥0)) (fun _ => one_pos) (t := fun _ => t) (q := fun _ => t + T) fun _ => le_self_add
      rwa [show ((fun _ => t + T : Unit → ℝ≥0) - fun _ => t) = fun _ => T from funext fun _ => add_tsub_cancel_left _ _] at this
    rw [a, b]
  have lf := left_far z (t + T)
  push_cast at lf
  have int : ∫⁻ y, lose go 1 (n + 1) ((sipper θ t T n).2 y) y P ∂law (off z) (mv 1 fun _ => t) ≤ T * ENNReal.ofReal (Real.exp (-(z ^ 2 * t / (8 * (1 + t))))) + ENNReal.ofReal (Real.exp (-(z ^ 2 / 2))) + (n * ENNReal.ofReal (Real.exp (-(z ^ 2 / 2)) * Real.exp (-(z ^ 2 * t / 8))) + n * ENNReal.ofReal ((1 + (t + T) : ℝ)⁻¹ * Real.exp (-(z ^ 2 / 2)))) := by
    refine (lintegral_mono point).trans ?_
    rw [lintegral_add_left (f := fun y => near.indicator (fun _ => (T : ℝ≥0∞)) y + ENNReal.ofReal (cert go y P⁻¹)) ((measurable_const.indicator nm).add m1), lintegral_add_left (measurable_const.indicator nm), lintegral_add_left ((m1.indicator fm).const_mul _), lintegral_const_mul' _ (fun y => ∫⁻ x, ENNReal.ofReal (cert go x (P + fun _ => T : Unit → ℝ≥0)⁻¹) ∂law y (mv P fun _ => T)) (by simp), tower,
      lintegral_const_mul' _ _ (by simp), lintegral_indicator_const nm, after_lint go_convex go_fin]
    gcongr
    · exact alarm hz ht hθ
    · exact missed hz ht hθ θ0
  have fst : lose go 1 (n + 2) (sipper θ t T n) (off z) 1 = ENNReal.ofReal (∑ i : Unit, (1 : Unit → ℝ) i * ((fun _ => t : Unit → ℝ≥0) i : ℝ) + cert go (off z) (1 : Unit → ℝ≥0)⁻¹) + ∫⁻ y, lose go 1 (n + 1) ((sipper θ t T n).2 y) y P ∂law (off z) (mv 1 fun _ => t) := rfl
  rw [fst]
  refine (add_le_add (ENNReal.ofReal_le_ofReal (q := t + Real.exp (-(z ^ 2 / 2))) (by simpa using c0)) int).trans (le_of_eq ?_)
  rw [← ENNReal.ofReal_natCast n, ← ENNReal.ofReal_coe_nnreal (p := T)]
  have ti : 0 ≤ (1 + (t + T) : ℝ)⁻¹ := by positivity
  rw [← ENNReal.ofReal_mul (p := (T : ℝ)) T.2, ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
  congr 1; ring

/-- **The lower side is nearly the square of the log.** The same body, start and line as `waits`; the rival's first ask is of `96 log z / z ^ 2` and not of one. The line loses at least `z ^ 4 / (420 log z)` times as much, and `z ≤ log N ≤ z ^ 2`. -/
theorem sips {z : ℝ} (hz : 100 ≤ z) : ∃ N : ℕ, 0 < N ∧ z ≤ Real.log N ∧ Real.log N ≤ z ^ 2 ∧ (∃ s, Line go 1 (fun _ => Set.univ) N 0 s (off z) 1) ∧
    ∃ s' : Plan Unit N, ∀ s, Line go 1 (fun _ => Set.univ) N 0 s (off z) 1 → ENNReal.ofReal (z ^ 4 / (420 * Real.log z)) * lose go 1 N s' (off z) 1 ≤ lose go 1 N s (off z) 1 := by
  have hz0 : 0 < z := by linarith
  have cz : cert go (off z) (1 : Unit → ℝ≥0)⁻¹ = ∫ x, max x 0 ∂gaussianReal (-z) 1 := by rw [go_cert (by simp [off, hz0.le])]; simp [off]
  have lo := some_more (z := z) (by linarith)
  have up : ∫ x, max x 0 ∂gaussianReal (-z) 1 ≤ Real.exp (-(z ^ 2 / 2)) := by
    have := far_little hz0.le (q := 1) le_rfl
    rwa [show (1 : ℝ).toNNReal⁻¹ = 1 by simp, one_mul] at this
  set c := ∫ x, max x 0 ∂gaussianReal (-z) 1 with hc
  set W := Real.exp (-(z ^ 2 / 2)) with hW
  have W0 : 0 < W := Real.exp_pos _
  have c0 : 0 < c := lt_of_lt_of_le (by positivity) lo
  have z2 : 10000 ≤ z ^ 2 := by nlinarith
  have wz : W * z ^ 2 ≤ 2 := by
    have h := Real.add_one_le_exp (z ^ 2 / 2)
    have e : W * Real.exp (z ^ 2 / 2) = 1 := by rw [hW, ← Real.exp_add]; simp
    nlinarith
  have c1 : c ≤ 1 := up.trans (Real.exp_le_one_iff.2 (by linarith))
  set X := z ^ 2 / (4 * c) with hX
  have Xc : X * c = z ^ 2 / 4 := by rw [hX]; field_simp
  have X2 : 2 ≤ X := by by_contra h; push Not at h; nlinarith
  set N := ⌊X⌋₊ with hN
  have N2 : 2 ≤ N := Nat.le_floor (by exact_mod_cast X2)
  have Nle : (N : ℝ) ≤ X := Nat.floor_le (by linarith)
  have Nge : X - 1 ≤ N := by have := Nat.lt_floor_add_one X; linarith
  have Nc : N * c ≤ z ^ 2 / 4 := (mul_le_mul_of_nonneg_right Nle c0.le).trans Xc.le
  have NW : N * W ≤ 24 * z ^ 4 := by
    have h1 : W ≤ c * (96 * z ^ 2) := by rwa [div_le_iff₀ (by positivity)] at lo
    calc N * W ≤ N * (c * (96 * z ^ 2)) := by gcongr
      _ = (N * c) * (96 * z ^ 2) := by ring
      _ ≤ z ^ 2 / 4 * (96 * z ^ 2) := by gcongr
      _ = _ := by ring
  set l := Real.log z with hl
  have el : Real.exp l = z := Real.exp_log hz0
  have l4 : 4 ≤ l := by
    rw [hl, Real.le_log_iff_exp_le hz0]
    have : Real.exp 4 = Real.exp 1 ^ 4 := by rw [← Real.exp_natCast_mul]; norm_num
    rw [this]
    calc Real.exp 1 ^ 4 ≤ 3 ^ 4 := by gcongr; linarith [BentBelief.Checks.e_up]
      _ ≤ z := by linarith
  have ls : 96 * l ≤ 1 / 5 * z ^ 2 := by
    have h1 : l ≤ 2 * √z := by
      have h := Real.add_one_le_exp (√z / 1)
      have h2 : Real.log √z = l / 2 := Real.log_sqrt hz0.le
      have h3 := Real.log_le_sub_one_of_pos (Real.sqrt_pos.2 hz0)
      linarith
    have r1 : 10 ≤ √z := by rw [Real.le_sqrt (by norm_num) hz0.le]; linarith
    have r2 := Real.sq_sqrt hz0.le
    have r3 : 1000 ≤ √z ^ 3 := by calc (1000 : ℝ) = 10 ^ 3 := by norm_num
                                    _ ≤ _ := by gcongr
    have : z ^ 2 = √z * √z ^ 3 := by calc z ^ 2 = (√z ^ 2) ^ 2 := by rw [r2]
                                      _ = _ := by ring
    rw [this]; nlinarith
  refine ⟨N, by omega, ?_, ?_, ⟨_, none_line (by linarith) Nc N 0 (by omega)⟩, ?_⟩
  · rw [Real.le_log_iff_exp_le (by exact_mod_cast (by omega : 0 < N))]
    refine le_trans ?_ Nge
    have h1 : z ^ 2 / 4 * Real.exp (z ^ 2 / 2) ≤ X := by
      rw [hX, le_div_iff₀ (by positivity)]
      have e : W * Real.exp (z ^ 2 / 2) = 1 := by rw [hW, ← Real.exp_add]; simp
      nlinarith [mul_le_mul_of_nonneg_right up (Real.exp_pos (z ^ 2 / 2)).le]
    have h2 : Real.exp z ≤ Real.exp (z ^ 2 / 2) := Real.exp_le_exp.2 (by nlinarith)
    have h3 : 1 ≤ Real.exp z := Real.one_le_exp hz0.le
    nlinarith
  · rw [Real.log_le_iff_le_exp (by exact_mod_cast (by omega : 0 < N))]
    have e : W * Real.exp (z ^ 2) = Real.exp (z ^ 2 / 2) := by rw [hW, ← Real.exp_add]; congr 1; ring
    have h1 : 24 * z ^ 4 ≤ Real.exp (z ^ 2 / 2) := by
      have h := Real.pow_div_factorial_le_exp (z ^ 2 / 2) (by positivity) 3
      have f3 : ((Nat.factorial 3 : ℕ) : ℝ) = 6 := by norm_num [Nat.factorial]
      rw [f3] at h
      have : 24 * z ^ 4 ≤ (z ^ 2 / 2) ^ 3 / 6 := by nlinarith [pow_pos hz0 4]
      linarith
    have h2 : N * W ≤ Real.exp (z ^ 2) * W := by rw [mul_comm (Real.exp (z ^ 2)), e]; exact NW.trans h1
    exact le_of_mul_le_mul_right h2 W0
  · obtain ⟨n, hn⟩ : ∃ n, N = n + 2 := ⟨N - 2, by omega⟩
    have nN : (n : ℝ) ≤ N := by rw [hn]; push_cast; linarith
    have line : ∀ s, Line go 1 (fun _ => Set.univ) N 0 s (off z) 1 → lose go 1 N s (off z) 1 = N * ENNReal.ofReal c := fun s hs => by
      rw [sits (by linarith) Nc N 0 s (by omega) hs, cz]
    set t : ℝ≥0 := (96 * l / z ^ 2).toNNReal with ht
    have tr : (t : ℝ) = 96 * l / z ^ 2 := Real.coe_toNNReal _ (by positivity)
    have t0 : 0 < t := Real.toNNReal_pos.2 (by positivity)
    have t0' : (0 : ℝ) < t := by exact_mod_cast t0
    have t5 : (t : ℝ) ≤ 1 / 5 := by rw [tr, div_le_iff₀ (by positivity)]; exact ls
    have zt : z ^ 2 * t = 96 * l := by rw [tr]; field_simp
    set T : ℝ≥0 := (z ^ 6).toNNReal with hT
    have Tr : (T : ℝ) = z ^ 6 := Real.coe_toNNReal _ (by positivity)
    have ep : ∀ k : ℕ, Real.exp (-(k * l)) = (z ^ k)⁻¹ := fun k => by rw [Real.exp_neg, Real.exp_natCast_mul, el]
    have θ0 : 0 ≤ z - z * t / (2 * (1 + t)) := by
      have : z * t / (2 * (1 + t)) ≤ z := by rw [div_le_iff₀ (by positivity)]; nlinarith
      linarith
    have r := sipper_loses hz0 t0 rfl θ0 T n
    have six : t + 2 * W + T * Real.exp (-(z ^ 2 * t / (8 * (1 + t)))) + n * (W * Real.exp (-(z ^ 2 * t / 8))) + n * ((1 + (t + T) : ℝ)⁻¹ * W) ≤ 104 * l / z ^ 2 := by
      have a1 : 2 * W ≤ 4 / z ^ 2 := by rw [le_div_iff₀ (by positivity)]; linarith
      have a2 : T * Real.exp (-(z ^ 2 * t / (8 * (1 + t)))) ≤ 1 / z ^ 2 := by
        have h1 : Real.exp (-(z ^ 2 * t / (8 * (1 + t)))) ≤ Real.exp (-((10 : ℕ) * l)) := Real.exp_le_exp.2 (neg_le_neg (by
          rw [zt, le_div_iff₀ (by positivity)]; push_cast; nlinarith))
        rw [ep] at h1
        calc _ ≤ z ^ 6 * (z ^ 10)⁻¹ := by rw [Tr]; gcongr
          _ = 1 / z ^ 2 * (z ^ 2)⁻¹ := by field_simp
          _ ≤ 1 / z ^ 2 * 1 := by gcongr; exact inv_le_one_of_one_le₀ (by linarith)
          _ = _ := mul_one _
      have a3 : n * (W * Real.exp (-(z ^ 2 * t / 8))) ≤ 1 / z ^ 2 := by
        have h1 : Real.exp (-(z ^ 2 * t / 8)) = (z ^ 12)⁻¹ := by rw [← ep, zt]; congr 1; push_cast; ring
        rw [h1, ← mul_assoc]
        calc _ ≤ 24 * z ^ 4 * (z ^ 12)⁻¹ := mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_right nN W0.le).trans NW) (by positivity)
          _ = 1 / z ^ 2 * (24 / z ^ 6) := by field_simp
          _ ≤ 1 / z ^ 2 * 1 := by
            gcongr; rw [div_le_one (by positivity)]
            have : (1 : ℝ) ≤ z ^ 4 := one_le_pow₀ (by linarith)
            calc (24 : ℝ) ≤ z ^ 2 * 1 := by linarith
              _ ≤ z ^ 2 * z ^ 4 := by gcongr
              _ = z ^ 6 := by ring
          _ = _ := mul_one _
      have a4 : n * ((1 + (t + T) : ℝ)⁻¹ * W) ≤ 24 / z ^ 2 := by
        have h1 : (1 + (t + T) : ℝ)⁻¹ ≤ (z ^ 6)⁻¹ := inv_anti₀ (by positivity) (by rw [Tr]; linarith)
        calc _ ≤ n * ((z ^ 6)⁻¹ * W) := by gcongr
          _ = (n * W) * (z ^ 6)⁻¹ := by ring
          _ ≤ 24 * z ^ 4 * (z ^ 6)⁻¹ := mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_right nN W0.le).trans NW) (by positivity)
          _ = _ := by field_simp
      calc _ ≤ 96 * l / z ^ 2 + 4 / z ^ 2 + 1 / z ^ 2 + 1 / z ^ 2 + 24 / z ^ 2 := by rw [← tr]; linarith
        _ = (96 * l + 30) / z ^ 2 := by ring
        _ ≤ _ := by gcongr; linarith
    clear_value N
    subst hn
    refine ⟨sipper (z - z * t / (2 * (1 + t))) t T n, fun s hs => ?_⟩
    rw [line s hs, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    calc ENNReal.ofReal (z ^ 4 / (420 * l)) * lose go 1 (n + 2) (sipper (z - z * t / (2 * (1 + t))) t T n) (off z) 1 ≤ ENNReal.ofReal (z ^ 4 / (420 * l)) * ENNReal.ofReal (104 * l / z ^ 2) := by gcongr; exact r.trans (ENNReal.ofReal_le_ofReal six)
      _ = ENNReal.ofReal (z ^ 4 / (420 * l) * (104 * l / z ^ 2)) := (ENNReal.ofReal_mul (by positivity)).symm
      _ ≤ _ := ENNReal.ofReal_le_ofReal (by
        have h1 := mul_le_mul_of_nonneg_right Nge c0.le
        have h2 : z ^ 4 / (420 * l) * (104 * l / z ^ 2) = 104 / 420 * z ^ 2 := by field_simp
        rw [h2]; nlinarith)

/-- **In `N` alone**: there are lives as long as you like where the line loses `(log N)² / (420 log log N)` times what another does. -/
theorem log_square (n₀ : ℕ) : ∃ (z : ℝ) (N : ℕ), n₀ ≤ N ∧ (∃ s, Line go 1 (fun _ => Set.univ) N 0 s (off z) 1) ∧
    ∃ s' : Plan Unit N, ∀ s, Line go 1 (fun _ => Set.univ) N 0 s (off z) 1 → ENNReal.ofReal (Real.log N ^ 2 / (420 * Real.log (Real.log N))) * lose go 1 N s' (off z) 1 ≤ lose go 1 N s (off z) 1 := by
  set z : ℝ := max 100 n₀
  have hz : 100 ≤ z := le_max_left _ _
  obtain ⟨N, N0, h1, h2, h3, s', h4⟩ := sips hz
  have Np : (0 : ℝ) < N := by exact_mod_cast N0
  refine ⟨z, N, ?_, h3, s', fun s hs => le_trans (mul_le_mul_left (ENNReal.ofReal_le_ofReal ?_) _) (h4 s hs)⟩
  · have := Real.log_le_sub_one_of_pos Np
    have : (n₀ : ℝ) ≤ z := le_max_right _ _
    exact_mod_cast (by linarith : (n₀ : ℝ) ≤ N)
  · have l0 : 0 < Real.log z := Real.log_pos (by linarith)
    have l1 : Real.log z ≤ Real.log (Real.log N) := Real.log_le_log (by linarith) h1
    have l2 : 0 ≤ Real.log N := by linarith
    calc Real.log N ^ 2 / (420 * Real.log (Real.log N)) ≤ (z ^ 2) ^ 2 / (420 * Real.log z) := by gcongr
      _ = _ := by ring
end Checks
end OneLineCorners
end Bamdp

#print axioms Bamdp.OneLineCorners.Checks.over_all
#print axioms Bamdp.OneLineCorners.Checks.one_number_any
#print axioms Bamdp.OneLineCorners.Checks.evenly_any
#print axioms Bamdp.OneLineCorners.Checks.by_counting
#print axioms Bamdp.OneLineCorners.Checks.there_is
#print axioms Bamdp.OneLineCorners.Checks.ray_closed
#print axioms Bamdp.OneLineCorners.Checks.lists_sit
#print axioms Bamdp.OneLineCorners.Checks.sips
#print axioms Bamdp.OneLineCorners.Checks.log_square
