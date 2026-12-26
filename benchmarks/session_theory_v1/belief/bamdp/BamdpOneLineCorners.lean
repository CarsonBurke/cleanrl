import BamdpCornersByDirection

/-!
# One line at corners: pay now and (episodes done + 1) times what isn't known next

**In short.** The agent asks, after `e` episodes, for the telling with the least of `price + (e + 1) · E[best pay not known after it]`. Over a whole life of any length, from any mean, for any convex best pay with bounded slope and prices above 0, it loses no more than some logs times what the best agent loses. The logs are not all slack. With the mean far from the corner it waits, then would ask for a lump, where a better agent sips and stops; there no fixed number does. So one ask of foresight is enough up to logs, and not enough up to a number.

**The model** is that of `BamdpCornersByDirection`: `d` directions with independent normal beliefs, precision `p i`; a telling of `t i` costs `a i · t i`; the answers come before the next episode; an episode loses `cert = E f - f (mean)`, what is hoped of the best pay beyond the pay of the best act for the mean. `f` is convex. `least` is the best agent, its asks out of a countable list `A`; the bounds hold beside every plan, measurable or not (`one_number_any`, `evenly_any` in `review/untilwrong/UntilWrongOneLineCorners.lean`).

* `twice`: asks are paid by not knowing, so the line's loss is at most twice the sum of its `cert`s.
* `line_within`: if at each record it can meet some ask it looks at brings `price + M · cert after` to `R` times the best agent's loss and `1 - δ` of what it is now, then it loses at most `2/δ · (1 + R (1 + log N))` times the best agent, for a life of `N`. `R` is a hypothesis here. Each `cert` falls by a share each episode but for `R · best / episode`; those sum to the log.
* `half_off`: a telling in proportion to the price at first sight takes off half of `cert`. `far_log`: that price at first sight is at most `cert` times `log (2 W / cert)`. So `R` is a log squared, not the fourth power of the mean's distance.
* `life_within`: the two together, `d` directions, with `κ` the most that what is known in one direction is worth over another.
* `one_number`: one number, all asks looked at, keys within `l`: at most `4 (1 + 384 L² (1 + log N))` times the best, with `L = 3 (1 + log (1 + 48 N W / B))`, `W = 2 l / √p`, `B = a p`. Any mean.
* `evenly`: many directions, if it looks only at tellings in proportion to what it knows; `κ` is then that of the start.
* `waits`: the other side. To go or to stay, one known, a telling costs one, the mean `z ≥ 100` widths off. There is an `N` with `log N ≤ z ^ 2` for which every line asks nothing all its life and loses at least `z ^ 2 / 30` times what a rival does, who asks once and then again only where the answer came nearer. So its factor is at least `log N / 30`: no number does. The review raises this to `(log N)² / (420 log log N)` for lives as long as you like (`log_square`).

| | factor over the best agent |
|---|---|
| any mean, one number | at most about `log² (N W / B) · log N` |
| `d` directions, asked evenly | at most about `d⁵ κ log² (d² N W / B) · log N` |
| mean far off, at some lengths | at least `(log N)² / (420 log log N)` (review) |

With `W / B = 2` the upper bounds say more than plain counting (`2 N`) only from some `10⁸` episodes for one number, and `2.5 · 10⁹` for two.

## What it does not say

* What power of the log is right. Between two, but for a log log, and three it is open.
* That the line is bad where the mean starts at the corner. `waits` needs the mean far off, and is about lives of some lengths, not all. Computed (job 47974 and before), the line loses 1.6 to 2.5 times the best there from `N` = 100 to 40000, growing slowly, and 3 to 6 times at `10⁴` from two to three widths off.
* Anything on living that tells for free, on answers in the same episode, on beliefs that hang together across directions, or on known moves being unknown.
* That `κ` stays small if the line may ask in any direction as it likes with `d ≥ 2`. There it is a hypothesis.
* How to find the least of the line.

**Not new in kind** (Frazier and Powell 2010; Ryzhov, Powell and Frazier 2012, eq. 14, https://people.orie.cornell.edu/pfrazier/pub/onlineKG.pdf): rules that weigh one more look against the loss of stopping now are old (one-step look-ahead, knowledge gradient), and that they fail where one look is worth next to nothing and many are worth much is a known fault of theirs. The bound over a whole life with the count of episodes done in place of the length, for any convex best pay, I have not seen stated; I have not searched.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal NNReal
namespace Bamdp
namespace OneLineCorners
open BentBelief (law Plan mv)
open ByDirection

universe u
variable {ι : Type u} [Fintype ι] [DecidableEq ι] {f : (ι → ℝ) → ℝ}

/-! ### The agent -/

/-- What isn't known once `t` is told, in the mean over the answer. -/
noncomputable def after (f : (ι → ℝ) → ℝ) (m : ι → ℝ) (p t : ι → ℝ≥0) : ℝ := ∫ y, cert f y (p + t)⁻¹ ∂law m (mv p t)

/-- **One line.** With `e` episodes done it takes, of the asks `O p` it looks at, the one with the least of `price + (e + 1) · (what isn't known after it)`. It chooses anew each episode, and isn't told how long it lives. -/
def Line (f : (ι → ℝ) → ℝ) (a : ι → ℝ) (O : (ι → ℝ≥0) → Set (ι → ℝ≥0)) : ∀ n, ℕ → Plan ι n → (ι → ℝ) → (ι → ℝ≥0) → Prop
  | 0, _, _, _, _ => True
  | n + 1, e, s, m, p => s.1 ∈ O p ∧ (∀ t ∈ O p, ∑ i, a i * s.1 i + (e + 1 : ℕ) * after f m p s.1 ≤ ∑ i, a i * t i + (e + 1 : ℕ) * after f m p t) ∧
      ∀ᵐ y ∂law m (mv p s.1), Line f a O n (e + 1) (s.2 y) y (p + s.1)

/-- What it doesn't know, summed over its episodes. -/
noncomputable def lacks (f : (ι → ℝ) → ℝ) : ∀ n, Plan ι n → (ι → ℝ) → (ι → ℝ≥0) → ℝ≥0∞
  | 0, _, _, _ => 0
  | n + 1, s, m, p => ENNReal.ofReal (cert f m p⁻¹) + ∫⁻ y, lacks f n (s.2 y) y (p + s.1) ∂law m (mv p s.1)

lemma inv_le {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (t : ι → ℝ≥0) (i) : (p + t)⁻¹ i ≤ p⁻¹ i := inv_anti₀ (hp i) (le_add_of_nonneg_right zero_le)
lemma mv_back {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (t : ι → ℝ≥0) : mv p t + (p + t)⁻¹ = p⁻¹ := funext fun i => tsub_add_cancel_of_le (inv_le hp t i)

lemma after_is (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (t : ι → ℝ≥0) :
    after f m p t = hope f m p⁻¹ - hope f m (mv p t) := by
  obtain ⟨i, e⟩ := hope_twice hc hi m (mv p t) (p + t)⁻¹
  rw [mv_back hp] at e
  simp only [after, cert]; rw [integral_sub i (hi _ _), e]; rfl

lemma after_nonneg (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) (p t : ι → ℝ≥0) : 0 ≤ after f m p t := integral_nonneg fun y => cert_nonneg hc hi y _

lemma mv_none (p : ι → ℝ≥0) : mv p 0 = 0 := funext fun i => by simp [mv]
lemma law_none (m : ι → ℝ) : law m (0 : ι → ℝ≥0) = Measure.dirac m := by
  ext s hs
  rw [← lintegral_indicator_one hs, untold, Measure.dirac_apply' _ hs]

lemma after_none (m : ι → ℝ) (p : ι → ℝ≥0) : after f m p 0 = cert f m p⁻¹ := by
  rw [after, mv_none, law_none, integral_dirac, add_zero]

lemma after_lint (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) (p t : ι → ℝ≥0) :
    ∫⁻ y, ENNReal.ofReal (cert f y (p + t)⁻¹) ∂law m (mv p t) = ENNReal.ofReal (after f m p t) :=
  (ofReal_integral_eq_lintegral_ofReal ((hope_twice hc hi m _ _).1.sub (hi _ _)) (.of_forall fun y => cert_nonneg hc hi y _)).symm

/-- **Asks are paid by not knowing.** -/
lemma twice (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {O : (ι → ℝ≥0) → Set (ι → ℝ≥0)} (h0 : ∀ q, 0 ∈ O q) :
    ∀ n e (s : Plan ι n) m p, Line f a O n e s m p → lose f a n s m p ≤ e * ENNReal.ofReal (cert f m p⁻¹) + 2 * lacks f n s m p := by
  intro n
  induction n with
  | zero => intro e s m p _; simp [lose]
  | succ n ih =>
    intro e s m p ⟨_, h2, h3⟩
    have st : 0 ≤ ∑ i, a i * (s.1 i : ℝ) := sum_nonneg fun i _ => mul_nonneg (ha i) (s.1 i).2
    have c0 := cert_nonneg hc hi m p⁻¹
    have a0 := after_nonneg hc hi m p s.1
    have pay : ENNReal.ofReal (∑ i, a i * s.1 i) + (e + 1 : ℕ) * ENNReal.ofReal (after f m p s.1) ≤ (e + 1 : ℕ) * ENNReal.ofReal (cert f m p⁻¹) := by
      have := h2 0 (h0 p)
      rw [after_none] at this
      rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add st (by positivity)]
      exact ENNReal.ofReal_le_ofReal (by simpa using this)
    have later : ∫⁻ y, lose f a n (s.2 y) y (p + s.1) ∂law m (mv p s.1) ≤ (e + 1 : ℕ) * ENNReal.ofReal (after f m p s.1) + 2 * ∫⁻ y, lacks f n (s.2 y) y (p + s.1) ∂law m (mv p s.1) := by
      refine (lintegral_mono_ae (h3.mono fun y hy => ih (e + 1) (s.2 y) y _ hy)).trans (le_of_eq ?_)
      rw [lintegral_add_left ((cert_meas hc hi _).const_mul _), lintegral_const_mul _ (cert_meas hc hi _), after_lint hc hi, lintegral_const_mul' _ _ (by simp)]
    calc lose f a (n + 1) s m p = ENNReal.ofReal (∑ i, a i * s.1 i) + ENNReal.ofReal (cert f m p⁻¹) + ∫⁻ y, lose f a n (s.2 y) y (p + s.1) ∂law m (mv p s.1) := by rw [lose, ENNReal.ofReal_add st c0]
      _ ≤ ENNReal.ofReal (∑ i, a i * s.1 i) + ENNReal.ofReal (cert f m p⁻¹) + ((e + 1 : ℕ) * ENNReal.ofReal (after f m p s.1) + 2 * ∫⁻ y, lacks f n (s.2 y) y (p + s.1) ∂law m (mv p s.1)) := by gcongr
      _ = (ENNReal.ofReal (∑ i, a i * s.1 i) + (e + 1 : ℕ) * ENNReal.ofReal (after f m p s.1)) + ENNReal.ofReal (cert f m p⁻¹) + 2 * ∫⁻ y, lacks f n (s.2 y) y (p + s.1) ∂law m (mv p s.1) := by ring
      _ ≤ (e + 1 : ℕ) * ENNReal.ofReal (cert f m p⁻¹) + ENNReal.ofReal (cert f m p⁻¹) + 2 * ∫⁻ y, lacks f n (s.2 y) y (p + s.1) ∂law m (mv p s.1) := by gcongr
      _ = _ := by rw [lacks]; push_cast; ring

/-! ### Where one ask takes off a share of what isn't known -/

/-- At `(m, p)`, for a life of `M` episodes, some ask it looks at brings `price + M · (what isn't known after it)` down to `R` times what the best agent loses and all but the share `δ` of what isn't known now. -/
def Helps (f : (ι → ℝ) → ℝ) (a : ι → ℝ) (A : Set (ι → ℝ≥0)) (O : (ι → ℝ≥0) → Set (ι → ℝ≥0)) (R δ : ℝ) (M : ℕ) (m : ι → ℝ) (p : ι → ℝ≥0) : Prop :=
  ∃ t ∈ O p, ENNReal.ofReal (∑ i, a i * t i + M * after f m p t) ≤ ENNReal.ofReal R * least f a A M m p + ENNReal.ofReal ((1 - δ) * (M * cert f m p⁻¹))

lemma least_mono' (a : ι → ℝ) (A) (m p) : Monotone fun n => least f a A n m p := monotone_nat_of_le_succ fun n => least_mono a A n m p

lemma lacks_le (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {A : Set (ι → ℝ≥0)} (hA : A.Countable) {O : (ι → ℝ≥0) → Set (ι → ℝ≥0)}
    {I : Set (ι → ℝ≥0)} (Ip : ∀ q ∈ I, ∀ i, 0 < q i) (IO : ∀ q ∈ I, ∀ t ∈ O q, q + t ∈ I) {R δ : ℝ} (hR : 0 ≤ R) (δ0 : 0 < δ) (δ1 : δ ≤ 1) {N : ℕ} (h : ∀ M ≤ N, 0 < M → ∀ m, ∀ q ∈ I, Helps f a A O R δ M m q) :
    ∀ n e (s : Plan ι n) m p, p ∈ I → e + n ≤ N → Line f a O n e s m p →
      lacks f n s m p ≤ ENNReal.ofReal δ⁻¹ * ENNReal.ofReal (cert f m p⁻¹) + ENNReal.ofReal (R / δ * ∑ j ∈ range n, ((e + j + 1 : ℕ) : ℝ)⁻¹) * least f a A N m p := by
  intro n
  induction n with
  | zero => intro e s m p _ _ _; simp [lacks]
  | succ n ih =>
    intro e s m p hp hN ⟨h1, h2, h3⟩
    have c0 := cert_nonneg hc hi m p⁻¹
    have a0 := after_nonneg hc hi m p s.1
    have E0 : (0 : ℝ) < (e + 1 : ℕ) := by positivity
    set L := least f a A N m p with hL
    have st : 0 ≤ ∑ i, a i * (s.1 i : ℝ) := sum_nonneg fun i _ => mul_nonneg (ha i) (s.1 i).2
    obtain ⟨t, ht, hh⟩ := h (e + 1) (by omega) (by omega) m p hp
    have key : ENNReal.ofReal (after f m p s.1) ≤ ENNReal.ofReal (R * ((e + 1 : ℕ) : ℝ)⁻¹) * L + ENNReal.ofReal (1 - δ) * ENNReal.ofReal (cert f m p⁻¹) := by
      have b : ENNReal.ofReal ((e + 1 : ℕ) * after f m p s.1) ≤ ENNReal.ofReal R * L + ENNReal.ofReal ((1 - δ) * ((e + 1 : ℕ) * cert f m p⁻¹)) := by
        refine (ENNReal.ofReal_le_ofReal ?_).trans (hh.trans (add_le_add_left (mul_le_mul_right (least_mono' a A m p (show e + 1 ≤ N by omega)) _) _))
        have := h2 t ht; linarith
      have b2 := mul_le_mul_right b (ENNReal.ofReal ((e + 1 : ℕ) : ℝ)⁻¹)
      rw [← ENNReal.ofReal_mul (by positivity), ← mul_assoc, inv_mul_cancel₀ E0.ne', one_mul, mul_add, ← mul_assoc, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity)] at b2
      refine b2.trans (le_of_eq ?_)
      have e2 : ((e + 1 : ℕ) : ℝ)⁻¹ * ((1 - δ) * ((e + 1 : ℕ) * cert f m p⁻¹)) = (1 - δ) * cert f m p⁻¹ := by field_simp
      rw [← ENNReal.ofReal_mul (by linarith), e2, mul_comm _ R]
    have hs0 : 0 ≤ ∑ j ∈ range n, ((e + 1 + j + 1 : ℕ) : ℝ)⁻¹ := sum_nonneg fun _ _ => by positivity
    have later : ∫⁻ y, lacks f n (s.2 y) y (p + s.1) ∂law m (mv p s.1) ≤ ENNReal.ofReal δ⁻¹ * ENNReal.ofReal (after f m p s.1) + ENNReal.ofReal (R / δ * ∑ j ∈ range n, ((e + 1 + j + 1 : ℕ) : ℝ)⁻¹) * L := by
      refine (lintegral_mono_ae (h3.mono fun y hy => ih (e + 1) (s.2 y) y _ (IO p hp _ h1) (by omega) hy)).trans ?_
      rw [lintegral_add_left ((cert_meas hc hi _).const_mul _), lintegral_const_mul _ (cert_meas hc hi _), after_lint hc hi, lintegral_const_mul _ (least_meas hc hi hA N _)]
      gcongr; exact told_free hc hi ha hA s.1 N m p (Ip p hp)
    calc lacks f (n + 1) s m p ≤ ENNReal.ofReal (cert f m p⁻¹) + (ENNReal.ofReal δ⁻¹ * (ENNReal.ofReal (R * ((e + 1 : ℕ) : ℝ)⁻¹) * L + ENNReal.ofReal (1 - δ) * ENNReal.ofReal (cert f m p⁻¹)) + ENNReal.ofReal (R / δ * ∑ j ∈ range n, ((e + 1 + j + 1 : ℕ) : ℝ)⁻¹) * L) := by
          rw [lacks]; gcongr; exact later.trans (by gcongr)
      _ = (ENNReal.ofReal 1 + ENNReal.ofReal δ⁻¹ * ENNReal.ofReal (1 - δ)) * ENNReal.ofReal (cert f m p⁻¹) + (ENNReal.ofReal δ⁻¹ * ENNReal.ofReal (R * ((e + 1 : ℕ) : ℝ)⁻¹) + ENNReal.ofReal (R / δ * ∑ j ∈ range n, ((e + 1 + j + 1 : ℕ) : ℝ)⁻¹)) * L := by rw [ENNReal.ofReal_one]; ring
      _ = _ := by
          rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add zero_le_one (mul_nonneg (by positivity) (by linarith)), ← ENNReal.ofReal_add (by positivity) (by positivity)]
          congr 3
          · field_simp; ring
          · rw [sum_range_succ', mul_add, add_comm]; congr 1
            · congr 1; exact sum_congr rfl fun j _ => by congr 2; omega
            · rw [add_zero]; field_simp

lemma cert_least {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) (A) {N : ℕ} (hN : 0 < N) (m p) : ENNReal.ofReal (cert f m p⁻¹) ≤ least f a A N m p := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
  exact le_iInf₂ fun q _ => le_trans (ENNReal.ofReal_le_ofReal (by
    have : 0 ≤ ∑ i, a i * (q i : ℝ) := sum_nonneg fun i _ => mul_nonneg (ha i) (q i).2
    linarith)) le_self_add

lemma shares : ∀ N : ℕ, 0 < N → ∑ j ∈ range N, ((j + 1 : ℕ) : ℝ)⁻¹ ≤ 1 + Real.log N
  | 1, _ => by simp
  | n + 2, _ => by
    have ih := shares (n + 1) (by omega)
    rw [sum_range_succ]
    have a0 : (0 : ℝ) < (n + 1 : ℕ) := by positivity
    have b0 : (0 : ℝ) < (n + 2 : ℕ) := by positivity
    have := Real.one_sub_inv_le_log_of_pos (div_pos b0 a0)
    rw [Real.log_div b0.ne' a0.ne', inv_div] at this
    have e : (1 : ℝ) - (n + 1 : ℕ) / (n + 2 : ℕ) = ((n + 1 + 1 : ℕ) : ℝ)⁻¹ := by push_cast; field_simp; ring
    linarith

/-- **The whole life, with `R` left open.** If at every record it may come to, and for every length of life up to `N`, one ask helps (`Helps`), then the line loses at most `2 / δ · (1 + R (1 + log N))` times what the best agent loses. -/
theorem line_within (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {A : Set (ι → ℝ≥0)} (hA : A.Countable) {O : (ι → ℝ≥0) → Set (ι → ℝ≥0)} (h0 : ∀ q, 0 ∈ O q)
    {I : Set (ι → ℝ≥0)} (Ip : ∀ q ∈ I, ∀ i, 0 < q i) (IO : ∀ q ∈ I, ∀ t ∈ O q, q + t ∈ I) {R δ : ℝ} (hR : 0 ≤ R) (δ0 : 0 < δ) (δ1 : δ ≤ 1) {N : ℕ} (h : ∀ M ≤ N, 0 < M → ∀ m, ∀ q ∈ I, Helps f a A O R δ M m q)
    (s : Plan ι N) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : p ∈ I) (hs : Line f a O N 0 s m p) :
    lose f a N s m p ≤ ENNReal.ofReal (2 / δ * (1 + R * (1 + Real.log N))) * least f a A N m p := by
  rcases Nat.eq_zero_or_pos N with h' | hN
  · subst h'; simp [lose]
  have l0 : 0 ≤ Real.log N := Real.log_natCast_nonneg N
  have hh : ∑ j ∈ range N, ((0 + j + 1 : ℕ) : ℝ)⁻¹ ≤ 1 + Real.log N := by
    simpa using shares N hN
  have t := twice hc hi ha h0 N 0 s m p hs
  rw [Nat.cast_zero, zero_mul, zero_add] at t
  refine t.trans ((mul_le_mul_right (lacks_le hc hi ha hA Ip IO hR δ0 δ1 h N 0 s m p hp (by omega) hs) 2).trans ?_)
  calc 2 * (ENNReal.ofReal δ⁻¹ * ENNReal.ofReal (cert f m p⁻¹) + ENNReal.ofReal (R / δ * ∑ j ∈ range N, ((0 + j + 1 : ℕ) : ℝ)⁻¹) * least f a A N m p)
      ≤ 2 * (ENNReal.ofReal δ⁻¹ * least f a A N m p + ENNReal.ofReal (R / δ * (1 + Real.log N)) * least f a A N m p) := by
        gcongr; exact cert_least ha A hN m p
    _ = ENNReal.ofReal 2 * (ENNReal.ofReal δ⁻¹ + ENNReal.ofReal (R / δ * (1 + Real.log N))) * least f a A N m p := by rw [show ENNReal.ofReal 2 = 2 by simp]; ring
    _ = _ := by rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul (by positivity)]; congr 2; field_simp

/-! ### `R` worked out -/

/-- **To be told `4 Z` times what is known takes off half**, if what is known by the price at first sight is `Z` times the certainty loss. In any body, by convexity. -/
lemma half_off [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {Z : ℝ≥0} (Z0 : 0 < Z)
    (h : ∑ i, p i * worth f m p i ≤ Z * cert f m p⁻¹) : after f m p ((4 * Z) • p) ≤ 1 / 2 * cert f m p⁻¹ := by
  have K0 : 0 < 4 * Z := by positivity
  have z0 : (0 : ℝ) < Z := by exact_mod_cast Z0
  have e : mv p ((4 * Z) • p) = (p + (4 * Z)⁻¹ • p)⁻¹ := funext fun i => by
    have pi0 : (0 : ℝ) < p i := by exact_mod_cast hp i
    have l := inv_le hp ((4 * Z) • p) i
    ext
    rw [mv, Pi.sub_apply, NNReal.coe_sub l]
    simp only [Pi.inv_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul, NNReal.coe_inv, NNReal.coe_add, NNReal.coe_mul, NNReal.coe_ofNat]
    field_simp; ring
  rw [after_is hc hi m hp, e]
  refine (held_total hc hi m (t := (4 * Z)⁻¹ • p) hp (worth_is hc hi m hp)).2.trans ?_
  have e2 : ∀ i, (((4 * Z)⁻¹ • p) i : ℝ) * p i / (p i + ((4 * Z)⁻¹ • p) i) * worth f m p i = (4 * Z + 1 : ℝ)⁻¹ * (p i * worth f m p i) := fun i => by
    have pi0 : (0 : ℝ) < p i := by exact_mod_cast hp i
    simp only [Pi.smul_apply, smul_eq_mul, NNReal.coe_inv, NNReal.coe_mul, NNReal.coe_ofNat]
    field_simp
  rw [sum_congr rfl fun i _ => e2 i, ← mul_sum]
  have c0 := cert_nonneg hc hi m p⁻¹
  calc 2 * ((4 * Z + 1 : ℝ)⁻¹ * ∑ i, p i * worth f m p i) ≤ 2 * ((4 * Z + 1 : ℝ)⁻¹ * (Z * cert f m p⁻¹)) := by gcongr
    _ = 2 * Z / (4 * Z + 1) * cert f m p⁻¹ := by ring
    _ ≤ _ := by refine mul_le_mul_of_nonneg_right ?_ c0; rw [div_le_iff₀ (by positivity)]; linarith

/-- The floor of `any_agent`, for a telling that costs the same in every direction. -/
lemma floor [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 < a i) (A : Set (ι → ℝ≥0)) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {B P : ℝ} (B0 : 0 < B) (hB : ∀ i, B ≤ a i * p i) {M : ℕ}
    (P0 : 0 < P) (hP : P ≤ M * cert f m p⁻¹) (h : P * ∑ i, p i * worth f m p i ≤ B * (cert f m p⁻¹ / (4 * (Fintype.card ι + 1)))) :
    ENNReal.ofReal (P / (6 * (Fintype.card ι + 1))) ≤ least f a A M m p := by
  have t0 : ∀ i, 0 < P / a i := fun i => div_pos P0 (ha i)
  have S0 := (held_total (t := 0) hc hi m hp (worth_is hc hi m hp)).1
  refine least_ge (any_agent hc hi (fun i => (ha i).le) hp (t := fun i => (P / a i).toNNReal) (fun i => Real.toNNReal_pos.2 (t0 i)) m ?_ hP fun i => ?_)
  · have : ∀ i ∈ univ, ((P / a i).toNNReal : ℝ) * p i / (p i + (P / a i).toNNReal) * worth f m p i ≤ P / B * (p i * worth f m p i) := fun i _ => by
      have pi0 : (0 : ℝ) < p i := by exact_mod_cast hp i
      rw [Real.coe_toNNReal _ (t0 i).le]
      have q := t0 i
      calc P / a i * p i / (p i + P / a i) * worth f m p i ≤ P / a i * worth f m p i := by
            refine mul_le_mul_of_nonneg_right ?_ (S0 i)
            rw [div_le_iff₀ (by positivity)]; nlinarith
        _ = P / (a i * p i) * (p i * worth f m p i) := by have := (ha i).ne'; field_simp
        _ ≤ _ := by have := S0 i; have := hB i; gcongr
    refine (sum_le_sum this).trans ?_
    rw [← mul_sum, div_mul_eq_mul_div, div_le_iff₀ B0]; linarith
  · rw [Real.coe_toNNReal _ (t0 i).le]; have := (ha i).ne'; exact le_of_eq (by field_simp)

/-- **One ask helps**, with `R = 96 d (d + 1) ^ 2 κ Z ^ 2`, if the prices of what is known are within `κ` of one another, and what is known by the price at first sight is at most `Z` certainty losses, or else the life is short. -/
lemma helps [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 < a i) (A : Set (ι → ℝ≥0)) {O : (ι → ℝ≥0) → Set (ι → ℝ≥0)} (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i)
    (h0 : 0 ∈ O p) (hO : ∀ K : ℝ≥0, K • p ∈ O p) {κ : ℝ} (hκ : ∀ i j, a i * p i ≤ κ * (a j * p j)) {Z : ℝ≥0} (hZ : 1 ≤ Z) {M : ℕ}
    (h : 0 < cert f m p⁻¹ → ∑ i, p i * worth f m p i ≤ Z * cert f m p⁻¹ ∨ ∀ i, 4 * (Fintype.card ι + 1) * (M * ∑ i, p i * worth f m p i) ≤ a i * p i) :
    Helps f a A O (96 * Fintype.card ι * (Fintype.card ι + 1) ^ 2 * κ * Z ^ 2) (1 / 2) M m p := by
  set d : ℝ := (Fintype.card ι : ℝ) with hd
  have d1 : 1 ≤ d := by rw [hd]; exact_mod_cast Fintype.card_pos
  have z1 : (1 : ℝ) ≤ Z := by exact_mod_cast hZ
  have pi0 : ∀ i, (0 : ℝ) < p i := fun i => by exact_mod_cast hp i
  obtain ⟨k, _, hk⟩ := exists_min_image univ (fun i => a i * (p i : ℝ)) univ_nonempty
  set B := a k * (p k : ℝ) with hB
  have B0 : 0 < B := mul_pos (ha k) (pi0 k)
  have κ1 : 1 ≤ κ := by have := hκ k k; rw [← hB] at this; nlinarith
  set γ := cert f m p⁻¹ with hγ
  set S := ∑ i, p i * worth f m p i with hS
  have c0 : 0 ≤ γ := cert_nonneg hc hi m p⁻¹
  have R6 : 6 * (d + 1) ≤ 96 * d * (d + 1) ^ 2 * κ * Z ^ 2 := by
    have h1 : 1 ≤ κ * (Z : ℝ) ^ 2 := one_le_mul_of_one_le_of_one_le κ1 (one_le_pow₀ z1)
    have h2 : 6 * (d + 1) ≤ 96 * d * (d + 1) ^ 2 := by nlinarith [mul_nonneg (sub_nonneg.2 d1) (show (0:ℝ) ≤ d + 1 by linarith)]
    calc 6 * (d + 1) ≤ 96 * d * (d + 1) ^ 2 * 1 := by linarith
      _ ≤ 96 * d * (d + 1) ^ 2 * (κ * Z ^ 2) := by gcongr
      _ = _ := by ring
  rcases (mul_nonneg (Nat.cast_nonneg (α := ℝ) M) c0).eq_or_lt with z | pos
  · refine ⟨0, h0, ?_⟩
    rw [after_none, ← hγ, ← z]; simp
  -- a short life: ask nothing
  have short : M * γ * S ≤ B * (γ / (4 * (d + 1))) → Helps f a A O (96 * d * (d + 1) ^ 2 * κ * Z ^ 2) (1 / 2) M m p := fun hs => by
    have fl := floor hc hi ha A m hp B0 (fun i => hk i (mem_univ i)) pos le_rfl hs
    rw [← hd] at fl
    refine ⟨0, h0, ?_⟩
    rw [after_none, ← hγ]
    refine le_trans (le_of_eq ?_) ((mul_le_mul' (ENNReal.ofReal_le_ofReal R6) fl).trans le_self_add)
    rw [← ENNReal.ofReal_mul (by positivity)]; congr 1
    simp only [Pi.zero_apply, NNReal.coe_zero, mul_zero, sum_const_zero, zero_add]; field_simp
  rcases h (pos_of_mul_pos_right pos (Nat.cast_nonneg M)) with h | h
  · set P := B / (4 * (d + 1) * Z) with hP
    have P0 : 0 < P := by positivity
    rcases le_or_gt (M * γ) P with hs | hl
    · refine short ?_
      calc M * γ * S ≤ P * (Z * γ) := mul_le_mul hs h (sum_nonneg fun i _ => mul_nonneg (pi0 i).le ((held_total (t := 0) hc hi m hp (worth_is hc hi m hp)).1 i)) P0.le
        _ = _ := by rw [hP]; field_simp
    · have fl := floor hc hi ha A m hp B0 (fun i => hk i (mem_univ i)) P0 hl.le ((mul_le_mul_of_nonneg_left h P0.le).trans (le_of_eq (by rw [hP, ← hd, ← hγ]; field_simp)))
      rw [← hd] at fl
      refine ⟨(4 * Z) • p, hO _, ?_⟩
      have half := half_off hc hi m hp (zero_lt_one.trans_le hZ) h
      rw [← hγ] at half
      have price : ∑ i, a i * (((4 * Z) • p) i : ℝ) ≤ 96 * d * (d + 1) ^ 2 * κ * Z ^ 2 * (P / (6 * (d + 1))) := by
        calc ∑ i, a i * (((4 * Z) • p) i : ℝ) ≤ ∑ _i : ι, 4 * Z * (κ * B) := sum_le_sum fun i _ => by
              simp only [Pi.smul_apply, smul_eq_mul, NNReal.coe_mul, NNReal.coe_ofNat]
              have := hκ i k
              calc a i * (4 * Z * p i) = 4 * Z * (a i * p i) := by ring
                _ ≤ _ := by gcongr
          _ = _ := by rw [sum_const, card_univ, nsmul_eq_mul, ← hd, hP]; field_simp; ring
      calc ENNReal.ofReal (∑ i, a i * (((4 * Z) • p) i : ℝ) + M * after f m p ((4 * Z) • p)) ≤ ENNReal.ofReal (96 * d * (d + 1) ^ 2 * κ * Z ^ 2 * (P / (6 * (d + 1))) + (1 - 1 / 2) * (M * γ)) := by
            refine ENNReal.ofReal_le_ofReal (add_le_add price ?_)
            calc M * after f m p ((4 * Z) • p) ≤ M * (1 / 2 * γ) := by gcongr
              _ = _ := by ring
        _ = ENNReal.ofReal (96 * d * (d + 1) ^ 2 * κ * Z ^ 2) * ENNReal.ofReal (P / (6 * (d + 1))) + ENNReal.ofReal ((1 - 1 / 2) * (M * γ)) := by
            rw [ENNReal.ofReal_add (by positivity) (by linarith), ENNReal.ofReal_mul (by positivity)]
        _ ≤ _ := by gcongr
  · refine short ?_
    have := h k
    rw [← hB] at this
    calc M * γ * S = γ / (4 * (d + 1)) * (4 * (d + 1) * (M * S)) := by field_simp
      _ ≤ γ / (4 * (d + 1)) * B := by gcongr
      _ = _ := by ring

/-! ### How far off a corner can matter -/

lemma pdf_is (m : ℝ) {q : ℝ} (hq : 0 < q) (x : ℝ) : gaussianPDFReal m q.toNNReal⁻¹ x = √(q / (2 * Real.pi)) * Real.exp (-(q * ((x - m) ^ 2 / 2))) := by
  have pi0 := Real.pi_pos
  rw [gaussianPDFReal, NNReal.coe_inv, Real.coe_toNNReal _ hq.le, ← Real.sqrt_inv]
  congr 2 <;> field_simp

/-- The mean at one width, taken at another. -/
lemma at_width {F : ℝ → ℝ} (m : ℝ) (Fi : ∀ v, Integrable F (gaussianReal m v)) {p q : ℝ} (hp : 0 < p) (hq : 0 < q) :
    Integrable (fun x => √(q / p) * (Real.exp ((p - q) * ((x - m) ^ 2 / 2)) * F x)) (gaussianReal m p.toNNReal⁻¹) ∧
      ∫ x, F x ∂gaussianReal m q.toNNReal⁻¹ = ∫ x, √(q / p) * (Real.exp ((p - q) * ((x - m) ^ 2 / 2)) * F x) ∂gaussianReal m p.toNNReal⁻¹ := by
  have pi0 := Real.pi_pos
  have nz : ∀ q : ℝ, 0 < q → q.toNNReal⁻¹ ≠ 0 := fun q hq => inv_ne_zero (Real.toNNReal_pos.2 hq).ne'
  have e : ∀ x, gaussianPDFReal m p.toNNReal⁻¹ x * (√(q / p) * (Real.exp ((p - q) * ((x - m) ^ 2 / 2)) * F x)) = gaussianPDFReal m q.toNNReal⁻¹ x * F x := fun x => by
    rw [pdf_is m hp, pdf_is m hq]
    have s : √(p / (2 * Real.pi)) * √(q / p) = √(q / (2 * Real.pi)) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; field_simp
    rw [show -(q * ((x - m) ^ 2 / 2)) = -(p * ((x - m) ^ 2 / 2)) + (p - q) * ((x - m) ^ 2 / 2) by ring, Real.exp_add, ← s]; ring
  constructor
  · have := Fi q.toNNReal⁻¹
    rw [gaussianReal_of_var_ne_zero _ (nz q hq), integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF _ _) (.of_forall fun x => gaussianPDF_lt_top)] at this
    rw [gaussianReal_of_var_ne_zero _ (nz p hp), integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF _ _) (.of_forall fun x => gaussianPDF_lt_top)]
    refine this.congr (.of_forall fun x => ?_)
    simp only [toReal_gaussianPDF, smul_eq_mul]; exact (e x).symm
  · rw [integral_gaussianReal_eq_integral_smul (nz q hq), integral_gaussianReal_eq_integral_smul (nz p hp)]
    exact integral_congr_ae (.of_forall fun x => by simpa [smul_eq_mul] using (e x).symm)

/-- **Where little is lost, little is it known by**: in one number, for anything not below 0, by how much its mean falls with what is known is at most a log of what it is at twice the width. -/
lemma one_far {F : ℝ → ℝ} (m : ℝ) (Fm : Measurable F) (Fi : ∀ v, Integrable F (gaussianReal m v)) (F0 : ∀ x, 0 ≤ F x) {p S γ : ℝ} (hp : 0 < p) (hγ : γ = ∫ x, F x ∂gaussianReal m p.toNNReal⁻¹) (γ0 : 0 < γ)
    (hS : HasDerivAt (fun q : ℝ => ∫ x, F x ∂gaussianReal m q.toNNReal⁻¹) (-S) p) :
    p * S ≤ γ * (4 / 3 * Real.log (2 * (∫ x, F x ∂gaussianReal m (p / 4).toNNReal⁻¹) / γ)) := by
  set μ := gaussianReal m p.toNNReal⁻¹ with hμ
  set X : ℝ → ℝ := fun x => p * ((x - m) ^ 2 / 2) with hX
  have X0 : ∀ x, 0 ≤ X x := fun x => by positivity
  -- the mean at what is known `p (1 - τ)`
  have at' : ∀ τ : ℝ, τ < 1 → Integrable (fun x => Real.exp (τ * X x) * F x) μ ∧ ∫ x, F x ∂gaussianReal m (p * (1 - τ)).toNNReal⁻¹ = √(1 - τ) * ∫ x, Real.exp (τ * X x) * F x ∂μ := fun τ hτ => by
    have t1 : 0 < 1 - τ := by linarith
    obtain ⟨i, e⟩ := at_width m Fi hp (mul_pos hp t1)
    have s : p * (1 - τ) / p = 1 - τ := by field_simp
    have x : ∀ x, (p - p * (1 - τ)) * ((x - m) ^ 2 / 2) = τ * X x := fun x => by simp only [hX]; ring
    simp only [s, x] at i e
    refine ⟨?_, by rw [e, integral_const_mul]⟩
    have := i.const_mul (√(1 - τ))⁻¹
    refine this.congr (.of_forall fun x => ?_)
    simp only; rw [← mul_assoc, inv_mul_cancel₀ (Real.sqrt_pos.2 t1).ne', one_mul]
  have iF : Integrable F μ := Fi _
  have iX : Integrable (fun x => X x * F x) μ := by
    refine ((at' (1 / 2) (by norm_num)).1.const_mul 2).mono' (by simp only [hX]; fun_prop) (.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (X0 x) (F0 x)), ← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ (F0 x)
    have := Real.add_one_le_exp (1 / 2 * X x); linarith
  set E := ∫ x, X x * F x ∂μ with hE
  set W : ℝ → ℝ := fun τ => ∫ x, Real.exp (τ * X x) * F x ∂μ with hW
  have low : ∀ τ < 1, γ + τ * E ≤ W τ := fun τ hτ => by
    have : ∫ x, (F x + τ * (X x * F x)) ∂μ = γ + τ * E := by rw [integral_add iF (iX.const_mul τ), integral_const_mul, ← hγ]
    rw [← this]
    refine integral_mono (iF.add (iX.const_mul τ)) (at' τ hτ).1 fun x => ?_
    have := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (τ * X x)) (F0 x)
    simp only; linarith
  have W0 : W 0 = γ := by simp only [hW, zero_mul, Real.exp_zero, one_mul]; exact hγ.symm
  have dW : HasDerivAt W (p * S + γ / 2) 0 := by
    have inner : HasDerivAt (fun τ : ℝ => p * (1 - τ)) (-p) 0 := by simpa using (((hasDerivAt_id (0 : ℝ)).const_sub 1).const_mul p)
    have h1 : HasDerivAt ((fun q : ℝ => ∫ x, F x ∂gaussianReal m q.toNNReal⁻¹) ∘ fun τ : ℝ => p * (1 - τ)) (-S * -p) 0 :=
      HasDerivAt.comp_of_eq (0 : ℝ) hS inner (by simp)
    have h2 : HasDerivAt (fun τ : ℝ => (√(1 - τ))⁻¹) (1 / 2) 0 := by
      have := (((hasDerivAt_id (0 : ℝ)).const_sub 1).sqrt (by simp)).fun_inv (by simp)
      refine this.congr_deriv ?_; simp; norm_num
    have h3 := h2.mul h1
    refine (h3.congr_of_eventuallyEq ?_).congr_deriv ?_
    · filter_upwards [gt_mem_nhds (show (0 : ℝ) < 1 by norm_num)] with τ hτ
      simp only [Pi.mul_apply, Function.comp, hW]
      rw [(at' τ hτ).2, ← mul_assoc, inv_mul_cancel₀ (Real.sqrt_pos.2 (by linarith)).ne', one_mul]
    · simp only [Function.comp, sub_zero, mul_one, Real.sqrt_one, inv_one, one_mul]; rw [← hγ]; ring
  have E_is : E = p * S + γ / 2 := by
    have d : HasDerivAt (fun τ => W τ - (γ + τ * E)) (p * S + γ / 2 - E) 0 := by
      exact (dW.fun_sub (((hasDerivAt_id (0 : ℝ)).mul_const E).const_add γ)).congr_deriv (by ring)
    have mn : IsLocalMin (fun τ => W τ - (γ + τ * E)) 0 := by
      filter_upwards [gt_mem_nhds (show (0 : ℝ) < 1 by norm_num)] with τ hτ
      have := low τ hτ; simp only [W0]; linarith
    have := mn.hasDerivAt_eq_zero d; linarith
  -- at twice the width
  set c := E / γ with hcE
  have jensen : γ * Real.exp (3 / 4 * c) ≤ W (3 / 4) := by
    have : ∫ x, Real.exp (3 / 4 * c) * ((1 - 3 / 4 * c) * F x + 3 / 4 * (X x * F x)) ∂μ = γ * Real.exp (3 / 4 * c) := by
      rw [integral_const_mul, integral_add (iF.const_mul _) (iX.const_mul _), integral_const_mul, integral_const_mul, ← hγ, ← hE, hcE]; field_simp; ring
    rw [← this]
    refine integral_mono (((iF.const_mul _).add (iX.const_mul _)).const_mul _) (at' (3 / 4) (by norm_num)).1 fun x => ?_
    have h1 := Real.add_one_le_exp (3 / 4 * X x - 3 / 4 * c)
    have h2 : Real.exp (3 / 4 * X x) = Real.exp (3 / 4 * c) * Real.exp (3 / 4 * X x - 3 / 4 * c) := by rw [← Real.exp_add]; congr 1; ring
    change Real.exp (3 / 4 * c) * ((1 - 3 / 4 * c) * F x + 3 / 4 * (X x * F x)) ≤ Real.exp (3 / 4 * X x) * F x
    rw [h2, mul_assoc (Real.exp (3 / 4 * c))]
    refine mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le
    have := mul_le_mul_of_nonneg_right h1 (F0 x); linarith
  have two : ∫ x, F x ∂gaussianReal m (p / 4).toNNReal⁻¹ = 1 / 2 * W (3 / 4) := by
    have := (at' (3 / 4) (by norm_num)).2
    rw [show p * (1 - 3 / 4) = p / 4 by ring, show (1 : ℝ) - 3 / 4 = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)] at this; exact this
  rw [two, show 2 * (1 / 2 * W (3 / 4)) = W (3 / 4) by ring]
  have l : 3 / 4 * c ≤ Real.log (W (3 / 4) / γ) := by
    rw [Real.le_log_iff_exp_le (div_pos (lt_of_lt_of_le (by positivity) jensen) γ0), le_div_iff₀ γ0]; linarith
  have : E = γ * c := by rw [hcE]; field_simp
  calc p * S ≤ E := by rw [E_is]; linarith
    _ = γ * (4 / 3 * (3 / 4 * c)) := by rw [this]; ring
    _ ≤ _ := by gcongr

/-- The certainty loss as the mean of something not below 0, of the direction `i` alone. -/
lemma one_way (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) (p : ι → ℝ≥0) (i : ι) : ∃ F : ℝ → ℝ, Measurable F ∧ (∀ x, 0 ≤ F x) ∧ (∀ v, Integrable F (gaussianReal (m i) v)) ∧
    ∀ c, ∫ x, F x ∂gaussianReal (m i) c = cert f m (Function.update p⁻¹ i c) := by
  obtain ⟨g, hg⟩ := line_under hc m
  set h : (ι → ℝ) → ℝ := fun y => f y - f m - g (y - m) with hh
  have h0 : ∀ y, 0 ≤ h y := fun y => by have := hg y; simp only [hh]; linarith
  have hm : Measurable h := (((cont hc).sub continuous_const).sub (g.continuous.comp (continuous_id.sub continuous_const))).measurable
  have ih : ∀ w, Integrable h (law m w) := fun w => ((hi m w).sub (integrable_const _)).sub (int_line g m w).1
  have eh : ∀ w, ∫ y, h y ∂law m w = cert f m w := fun w => by
    simp only [hh]
    rw [integral_sub (f := fun y => f y - f m) (g := fun y => g (y - m)) ((hi m w).sub (integrable_const _)) (int_line g m w).1, integral_sub (hi m w) (integrable_const _), (int_line g m w).2]
    simp only [integral_const, probReal_univ, one_smul, sub_zero]; rfl
  have two : ∀ c, Integrable (fun q : (ι → ℝ) × ℝ => h (Function.update q.1 i q.2)) ((law m p⁻¹).prod (gaussianReal (m i) c)) := fun c => by
    have := ih (Function.update p⁻¹ i c)
    rw [← anew, integrable_map_measure hm.aestronglyMeasurable (anew_meas i).aemeasurable] at this; exact this
  refine ⟨fun x => ∫ y, h (Function.update y i x) ∂law m p⁻¹, ?_, fun x => integral_nonneg fun y => h0 _, fun c => (two c).integral_prod_right, fun c => ?_⟩
  · have : StronglyMeasurable (Function.uncurry fun (x : ℝ) (y : ι → ℝ) => h (Function.update y i x)) := (hm.comp ((anew_meas i).comp measurable_swap)).stronglyMeasurable
    exact this.integral_prod_right.measurable
  · rw [← eh, ← anew, integral_map (anew_meas i).aemeasurable hm.aestronglyMeasurable]
    exact (integral_prod_symm _ (two c)).symm

/-- **What is known by the price at first sight is at most a log of certainty losses**: the log of what the loss would be at twice the width of one direction, over what it is. -/
lemma far_log (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {W : ℝ} (hW : ∀ i, cert f m (Function.update p i (p i / 4))⁻¹ ≤ W) (γ0 : 0 < cert f m p⁻¹) :
    ∑ i, p i * worth f m p i ≤ cert f m p⁻¹ * (4 / 3 * Fintype.card ι * Real.log (2 * W / cert f m p⁻¹)) := by
  have one : ∀ i ∈ univ, p i * worth f m p i ≤ cert f m p⁻¹ * (4 / 3 * Real.log (2 * W / cert f m p⁻¹)) := fun i _ => by
    have p0 : (0 : ℝ) < p i := by exact_mod_cast hp i
    obtain ⟨F, Fm, F0, Fi, Fe⟩ := one_way hc hi m p i
    have up : ∀ c : ℝ≥0, Function.update p⁻¹ i c⁻¹ = (Function.update p i c)⁻¹ := fun c => by
      funext j; rcases eq_or_ne j i with rfl | hj
      · simp
      · simp [Function.update_of_ne hj]
    have e1 : cert f m p⁻¹ = ∫ x, F x ∂gaussianReal (m i) (p i : ℝ).toNNReal⁻¹ := by
      rw [Fe, up, Real.toNNReal_coe, Function.update_eq_self]
    have dS : HasDerivAt (fun q : ℝ => ∫ x, F x ∂gaussianReal (m i) q.toNNReal⁻¹) (-(worth f m p i)) (p i) := by
      have h := worth_is hc hi m hp i
      have inner : HasDerivAt (fun q : ℝ => q - p i) 1 (p i : ℝ) := (hasDerivAt_id _).sub_const _
      have o := (HasDerivAt.comp_of_eq (p i : ℝ) h inner (by simp)).sub_const (f m)
      refine (o.congr_of_eventuallyEq (.of_forall fun q => ?_)).congr_deriv (by ring)
      simp only [Function.comp, heldAt]; rw [Fe, up, cert]; simp
    have key := one_far (m i) Fm Fi F0 p0 e1 γ0 dS
    have e4 : ∫ x, F x ∂gaussianReal (m i) ((p i : ℝ) / 4).toNNReal⁻¹ = cert f m (Function.update p i (p i / 4))⁻¹ := by
      rw [Fe, up]; congr 3; ext; rw [Real.coe_toNNReal _ (by positivity)]; simp
    rw [e4] at key
    refine key.trans ?_
    have h1 := cert_nonneg hc hi m (Function.update p i (p i / 4))⁻¹
    rcases h1.eq_or_lt with z | pos
    · -- then nothing is lost at this width either
      rw [← z, mul_zero, zero_div, Real.log_zero, mul_zero, mul_zero]
      rcases le_or_gt 1 (2 * W / cert f m p⁻¹) with h | h
      · have := Real.log_nonneg h; positivity
      · exfalso
        have n4 : (p i / 4)⁻¹ ≠ 0 := inv_ne_zero (div_pos (hp i) (by norm_num)).ne'
        have fz : F =ᵐ[gaussianReal (m i) (p i / 4)⁻¹] 0 := by
          refine (integral_eq_zero_iff_of_nonneg F0 (Fi _)).1 ?_
          rw [Fe, up]; exact z.symm
        have : ∫ x, F x ∂gaussianReal (m i) (p i : ℝ).toNNReal⁻¹ = 0 := by
          refine integral_eq_zero_of_ae ?_
          exact ((gaussianReal_absolutelyContinuous _ (by rw [Real.toNNReal_coe]; exact inv_ne_zero (hp i).ne')).trans (gaussianReal_absolutelyContinuous' _ n4)).ae_eq fz
        rw [← e1] at this; linarith
    · have := hW i
      gcongr
  refine (sum_le_sum one).trans (le_of_eq ?_)
  rw [sum_const, card_univ, nsmul_eq_mul]; ring

/-- The log that stands for how far off a corner may lie and still matter within `N` episodes. -/
noncomputable def reach (d N : ℕ) (W B : ℝ) : ℝ≥0 := (3 * d * (1 + Real.log (1 + 24 * d * (d + 1) * N * W / B))).toNNReal

/-- **The whole life, `R` worked out.** Any convex best pay. `W`: what is lost at most at a record, were one direction known a quarter as well. `B`: the least price of all that is known in a direction. `κ`: how far those prices may come apart between directions. The line loses at most `4 (1 + 96 d (d + 1) ^ 2 κ L ^ 2 (1 + log N))` times what the best agent loses, `L = 3 d (1 + log (1 + 24 d (d + 1) N W / B))`. -/
theorem life_within [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {A : Set (ι → ℝ≥0)} (hA : A.Countable) {O : (ι → ℝ≥0) → Set (ι → ℝ≥0)}
    {I : Set (ι → ℝ≥0)} (Ip : ∀ q ∈ I, ∀ i, 0 < q i) (IO : ∀ q ∈ I, ∀ t ∈ O q, q + t ∈ I) (hO : ∀ q, ∀ K : ℝ≥0, K • q ∈ O q) {κ : ℝ} (hκ : ∀ q ∈ I, ∀ i j, a i * q i ≤ κ * (a j * q j))
    {W B : ℝ} (W0 : 0 < W) (hW : ∀ y, ∀ q ∈ I, ∀ i, cert f y (Function.update q i (q i / 4))⁻¹ ≤ W) (B0 : 0 < B) (hB : ∀ q ∈ I, ∀ i, B ≤ a i * q i) {N : ℕ}
    (s : Plan ι N) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : p ∈ I) (hs : Line f a O N 0 s m p) :
    lose f a N s m p ≤ ENNReal.ofReal (4 * (1 + 96 * Fintype.card ι * (Fintype.card ι + 1) ^ 2 * κ * reach (Fintype.card ι) N W B ^ 2 * (1 + Real.log N))) * least f a A N m p := by
  have h0 : ∀ q, 0 ∈ O q := fun q => by simpa using hO q 0
  have κ0 : 0 ≤ κ := by
    obtain ⟨k⟩ := ‹Nonempty ι›
    have h1 := hκ p hp k k; have h2 := B0.trans_le (hB p hp k); nlinarith
  set d : ℝ := (Fintype.card ι : ℝ) with hd
  have d1 : 1 ≤ d := by rw [hd]; exact_mod_cast Fintype.card_pos
  set u : ℝ := 24 * d * (d + 1) * N * W / B with hu
  have u0 : 0 ≤ u := by positivity
  have l0 : 0 ≤ Real.log (1 + u) := Real.log_nonneg (by linarith)
  have Le : (reach (Fintype.card ι) N W B : ℝ) = 3 * d * (1 + Real.log (1 + u)) := by rw [reach, Real.coe_toNNReal _ (by positivity)]
  have L1 : 1 ≤ reach (Fintype.card ι) N W B := by
    rw [← NNReal.coe_le_coe, Le, NNReal.coe_one]; nlinarith
  have := line_within hc hi (fun i => (ha i).le) hA h0 Ip IO (R := 96 * d * (d + 1) ^ 2 * κ * reach (Fintype.card ι) N W B ^ 2) (δ := 1 / 2) (by positivity) (by norm_num) (by norm_num) (N := N) (fun M hM M0 y q hq => by
    refine helps hc hi ha A y (Ip q hq) (h0 q) (hO q) (hκ q hq) L1 fun γ0 => ?_
    rw [← hd, Le]
    set γ := cert f y q⁻¹ with hγ
    set S := ∑ i, q i * worth f y q i with hS
    by_contra hn
    push Not at hn
    obtain ⟨big, k, hk⟩ := hn
    have hB' := (hB q hq k).trans_lt hk
    have MN : (M : ℝ) ≤ N := by exact_mod_cast hM
    have S0 : 0 < S := lt_trans (by positivity) big
    have N0 : (0 : ℝ) < N := lt_of_lt_of_le (by exact_mod_cast M0) MN
    have far := far_log hc hi y (Ip q hq) (hW y q hq) γ0
    rw [← hd, ← hγ, ← hS] at far
    set ζ := S / γ with hζ
    have ζ0 : 0 < ζ := div_pos S0 γ0
    have Sζ : S = γ * ζ := by rw [hζ]; field_simp
    have far' : ζ ≤ 4 / 3 * d * Real.log (2 * W / γ) := by rw [Sζ] at far; exact le_of_mul_le_mul_left far γ0
    have big' : 3 * d * (1 + Real.log (1 + u)) < ζ := by rw [Sζ] at big; exact lt_of_mul_lt_mul_left (by linarith) γ0.le
    have g1 : 2 * W / γ ≤ u * (ζ / (8 / 3 * d)) := by
      rw [div_le_iff₀ γ0]
      have : B ≤ 4 * (d + 1) * (N * S) := hB'.le.trans (by gcongr)
      have e : u * (ζ / (8 / 3 * d)) * γ = 9 * (d + 1) * N * W * S / B := by rw [hu, Sζ]; field_simp; norm_num
      rw [e, le_div_iff₀ B0]
      calc 2 * W * B ≤ 2 * W * (4 * (d + 1) * (N * S)) := by gcongr
        _ = 8 * ((d + 1) * N * W * S) := by ring
        _ ≤ 9 * ((d + 1) * N * W * S) := by gcongr; norm_num
        _ = _ := by ring
    have u1 : 0 < u := by positivity
    have c0 : 0 < ζ / (8 / 3 * d) := by positivity
    have g2 : Real.log (2 * W / γ) ≤ Real.log (1 + u) + ζ / (8 / 3 * d) := by
      refine (Real.log_le_log (by positivity) g1).trans ?_
      rw [Real.log_mul u1.ne' c0.ne']
      have := Real.log_le_log u1 (show u ≤ 1 + u by linarith)
      have := Real.log_le_sub_one_of_pos c0; linarith
    have g3 : ζ ≤ 4 / 3 * d * Real.log (1 + u) + ζ / 2 := by
      calc ζ ≤ 4 / 3 * d * (Real.log (1 + u) + ζ / (8 / 3 * d)) := far'.trans (by gcongr)
        _ = _ := by field_simp; ring
    nlinarith [mul_nonneg (show (0 : ℝ) ≤ d by linarith) l0]) s m hp hs
  refine this.trans (le_of_eq ?_)
  congr 2; ring

/-! ### One number, and asks that are even -/

/-- Bounded keys, `l i` in the direction `i`: what is lost is no more than the widths by them. -/
lemma keys_bound (hi : ∀ m w, Integrable f (law m w)) {l : ι → ℝ} (hl : ∀ y z, |f y - f z| ≤ ∑ i, l i * |y i - z i|) (l0 : ∀ i, 0 ≤ l i) (m : ι → ℝ) (w : ι → ℝ≥0) (hw : ∀ i, w i ≠ 0) :
    cert f m w ≤ ∑ i, l i * √(w i) := by
  have ii : ∀ i, Integrable (fun y : ι → ℝ => |y i - m i|) (law m w) := fun i =>
    integrable_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (f := fun x => |x - m i|) ((Adapting.int_id (m i) (w i)).sub (integrable_const _)).abs
  have one : ∀ i, ∫ y, |y i - m i| ∂law m w ≤ √(w i) := fun i => by
    have w0 : (0 : ℝ) < w i := by exact_mod_cast pos_iff_ne_zero.2 (hw i)
    have s0 := Real.sqrt_pos.2 w0
    have e := integral_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (i := i) (f := fun x : ℝ => |x - m i|) (by fun_prop)
    refine (le_of_eq e).trans ?_
    have i1 : Integrable (fun x : ℝ => (x - m i) ^ 2) (gaussianReal (m i) (w i)) := by
      have := ((memLp_id_gaussianReal (μ := m i) (v := w i) 2).sub (memLp_const (m i))).integrable_sq; simpa using this
    have v : ∫ x, (x - m i) ^ 2 ∂gaussianReal (m i) (w i) = w i := by
      have := variance_id_gaussianReal (μ := m i) (v := w i)
      rw [variance_eq_integral (by fun_prop)] at this
      simpa [integral_id_gaussianReal] using this
    calc ∫ x, |x - m i| ∂gaussianReal (m i) (w i) ≤ ∫ x, (2 * √(w i))⁻¹ * ((x - m i) ^ 2 + w i) ∂gaussianReal (m i) (w i) := by
          refine integral_mono (((Adapting.int_id (m i) (w i)).sub (integrable_const _)).abs) ((i1.add (integrable_const _)).const_mul _) fun x => ?_
          simp only
          rw [inv_mul_eq_div, le_div_iff₀ (by positivity)]
          nlinarith [sq_nonneg (|x - m i| - √(w i)), sq_abs (x - m i), Real.sq_sqrt w0.le]
      _ = √(w i) := by
          rw [integral_const_mul, integral_add i1 (integrable_const _), v]
          simp only [integral_const, probReal_univ, one_smul]
          nth_rw 2 3 [← Real.sq_sqrt w0.le]; field_simp; ring
  have : cert f m w = ∫ y, (f y - f m) ∂law m w := by rw [integral_sub (hi m w) (integrable_const _)]; simp [cert, hope]
  rw [this]
  calc ∫ y, (f y - f m) ∂law m w ≤ ∫ y, ∑ i, l i * |y i - m i| ∂law m w := integral_mono ((hi m w).sub (integrable_const _)) (integrable_finsetSum _ fun i _ => (ii i).const_mul _) fun y => (le_abs_self _).trans (hl y m)
    _ = ∑ i, l i * ∫ y, |y i - m i| ∂law m w := by rw [integral_finsetSum _ fun i _ => (ii i).const_mul _]; simp only [integral_const_mul]
    _ ≤ _ := sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (one i) (l0 i)

lemma keys_finite (hc : ConvexOn ℝ Set.univ f) {l : ι → ℝ} (hl : ∀ y z, |f y - f z| ≤ ∑ i, l i * |y i - z i|) (l0 : ∀ i, 0 ≤ l i) (m : ι → ℝ) (w) : Integrable f (law m w) := by
  refine finite_hope hc (A := |f 0|) (B := ∑ i, l i) (fun v => ?_) m w
  have h := hl v 0
  have h2 : ∑ i, l i * |v i - (0 : ι → ℝ) i| ≤ (∑ i, l i) * ∑ i, |v i| := by
    rw [sum_mul]; refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (l0 i)
    simpa using single_le_sum (f := fun i => |v i|) (fun _ _ => abs_nonneg _) (mem_univ i)
  have := abs_sub_abs_le_abs_sub (f v) (f 0); linarith

/-- With bounded keys, `W` for all records at which no less is known than at the start. -/
lemma keys_wide (hc : ConvexOn ℝ Set.univ f) {l : ι → ℝ} (hl : ∀ y z, |f y - f z| ≤ ∑ i, l i * |y i - z i|) (l0 : ∀ i, 0 ≤ l i) {p q : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (hq : p ≤ q) (y : ι → ℝ) (i : ι) :
    cert f y (Function.update q i (q i / 4))⁻¹ ≤ ∑ j, l j * (2 / √(p j)) := by
  have q0 : ∀ j, 0 < q j := fun j => (hp j).trans_le (hq j)
  have b : ∀ j, q j / 4 ≤ Function.update q i (q i / 4) j := fun j => by
    rcases eq_or_ne j i with rfl | h
    · simp
    · rw [Function.update_of_ne h]; exact div_le_self zero_le (by norm_num)
  refine (keys_bound (keys_finite hc hl l0) hl l0 y _ fun j => inv_ne_zero ((div_pos (q0 j) (by norm_num)).trans_le (b j)).ne').trans (sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (l0 j))
  have p0 : (0 : ℝ) < p j := by exact_mod_cast hp j
  have h : ((Function.update q i (q i / 4))⁻¹ j : ℝ≥0) ≤ (p j / 4)⁻¹ := inv_anti₀ (div_pos (hp j) (by norm_num)) ((by gcongr; exact hq j : p j / 4 ≤ q j / 4).trans (b j))
  calc √(((Function.update q i (q i / 4))⁻¹ j : ℝ≥0) : ℝ) ≤ √(((p j / 4)⁻¹ : ℝ≥0) : ℝ) := Real.sqrt_le_sqrt (by exact_mod_cast h)
    _ = _ := by
      rw [show (((p j / 4)⁻¹ : ℝ≥0) : ℝ) = 2 ^ 2 / p j by simp; norm_num, Real.sqrt_div (by norm_num), Real.sqrt_sq (by norm_num)]

/-- **One number, any convex best pay with keys within `l`, from any mean**, all asks looked at: the log three times. -/
theorem one_number [Unique ι] (hc : ConvexOn ℝ Set.univ f) {l : ℝ} (l0 : 0 < l) (hl : ∀ y z, |f y - f z| ≤ ∑ i, l * |y i - z i|) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {A : Set (ι → ℝ≥0)} (hA : A.Countable) {N : ℕ}
    (s : Plan ι N) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (hs : Line f a (fun _ => Set.univ) N 0 s m p) :
    lose f a N s m p ≤ ENNReal.ofReal (4 * (1 + 384 * reach 1 N (2 * l / √(p default)) (a default * p default) ^ 2 * (1 + Real.log N))) * least f a A N m p := by
  have p0 : (0 : ℝ) < p default := by exact_mod_cast hp default
  have h := life_within hc (keys_finite hc hl fun _ => l0.le) ha hA (O := fun _ => Set.univ) (I := {q | p ≤ q}) (fun q hq i => (hp i).trans_le (hq i)) (fun q hq t _ i => (hq i).trans (le_add_of_nonneg_right zero_le)) (fun _ _ => trivial)
    (κ := 1) (fun q hq i j => by rw [Subsingleton.elim i j, one_mul]) (W := 2 * l / √(p default)) (B := a default * p default) (by positivity)
    (fun y q hq i => (keys_wide hc hl (fun _ => l0.le) hp hq y i).trans (le_of_eq (by rw [univ_unique, sum_singleton]; ring))) (mul_pos (ha _) p0)
    (fun q hq i => by rw [Subsingleton.elim i default]; exact mul_le_mul_of_nonneg_left (by exact_mod_cast hq default) (ha _).le) s m (Set.mem_ofPred.2 le_rfl) hs
  refine h.trans (le_of_eq ?_)
  rw [Fintype.card_unique]; congr 3; push_cast; ring

/-- **Many directions, if it asks evenly**: it looks only at tellings of some times all that is known. `κ` is then what it is at the start. -/
theorem evenly [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) {l : ι → ℝ} (l0 : ∀ i, 0 < l i) (hl : ∀ y z, |f y - f z| ≤ ∑ i, l i * |y i - z i|) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {A : Set (ι → ℝ≥0)} (hA : A.Countable) {N : ℕ}
    (s : Plan ι N) (m : ι → ℝ) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {κ B : ℝ} (hκ : ∀ i j, a i * p i ≤ κ * (a j * p j)) (B0 : 0 < B) (hB : ∀ i, B ≤ a i * p i) (hs : Line f a (fun q => {t | ∃ K : ℝ≥0, t = K • q}) N 0 s m p) :
    lose f a N s m p ≤ ENNReal.ofReal (4 * (1 + 96 * Fintype.card ι * (Fintype.card ι + 1) ^ 2 * κ * reach (Fintype.card ι) N (∑ j, l j * (2 / √(p j))) B ^ 2 * (1 + Real.log N))) * least f a A N m p := by
  have p0 : ∀ i, (0 : ℝ) < p i := fun i => by exact_mod_cast hp i
  have big : ∀ c : ℝ≥0, 1 ≤ c → p ≤ c • p := fun c hc i => by simpa using mul_le_mul_left hc (p i)
  refine life_within hc (keys_finite hc hl fun i => (l0 i).le) ha hA (O := fun q => {t | ∃ K : ℝ≥0, t = K • q}) (I := {q | ∃ c : ℝ≥0, 1 ≤ c ∧ q = c • p}) ?_ ?_ (fun q K => ⟨K, rfl⟩) ?_ (sum_pos (fun j _ => by have := l0 j; have := Real.sqrt_pos.2 (p0 j); positivity) univ_nonempty) ?_ B0 ?_ s m ⟨1, le_rfl, by simp⟩ hs
  · rintro q ⟨c, c1, rfl⟩ i; exact (hp i).trans_le (big c c1 i)
  · rintro q ⟨c, c1, rfl⟩ t ⟨K, rfl⟩; exact ⟨(1 + K) * c, one_le_mul_of_one_le_of_one_le (le_add_of_nonneg_right zero_le) c1, by rw [mul_smul, add_smul, one_smul]⟩
  · rintro q ⟨c, c1, rfl⟩ i j
    have := mul_le_mul_of_nonneg_left (hκ i j) c.2
    simp only [Pi.smul_apply, smul_eq_mul, NNReal.coe_mul]
    calc a i * (c * p i) = c * (a i * p i) := by ring
      _ ≤ c * (κ * (a j * p j)) := this
      _ = _ := by ring
  · rintro y q ⟨c, c1, rfl⟩ i; exact keys_wide hc hl (fun i => (l0 i).le) hp (big c c1) y i
  · rintro q ⟨c, c1, rfl⟩ i
    exact (hB i).trans (mul_le_mul_of_nonneg_left (by exact_mod_cast big c c1 i) (ha i).le)

/-! ### Off the corner it waits for a lump, and the best agent sips -/

/-- One corner in one number, the mean `z` widths off it: go or stay, to go pays `v`. -/
def go (v : Unit → ℝ) : ℝ := max (v ()) 0

lemma go_convex : ConvexOn ℝ Set.univ go := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb _ => ?_⟩
  simp only [go, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  refine max_le (add_le_add (mul_le_mul_of_nonneg_left (le_max_left _ _) ha) (mul_le_mul_of_nonneg_left (le_max_left _ _) hb)) (by positivity)

lemma go_keys (y z : Unit → ℝ) : |go y - go z| ≤ ∑ i, 1 * |y i - z i| := by
  simp only [go, one_mul, univ_unique, sum_singleton]; exact abs_max_sub_max_le_abs _ _ _

lemma go_fin (m : Unit → ℝ) (w) : Integrable go (law m w) := keys_finite go_convex go_keys (fun _ => zero_le_one) m w

lemma int_max (m : ℝ) (v) : Integrable (fun x : ℝ => max x 0) (gaussianReal m v) := (Adapting.int_id m v).sup (integrable_const 0)

lemma go_hope (m : Unit → ℝ) (w) : hope go m w = ∫ x, max x 0 ∂gaussianReal (m ()) (w ()) :=
  integral_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (i := ()) (f := fun x : ℝ => max x 0) (by fun_prop)

lemma go_cert {m : Unit → ℝ} (h : m () ≤ 0) (w) : cert go m w = ∫ x, max x 0 ∂gaussianReal (m ()) (w ()) := by rw [cert, go_hope, go, max_eq_right h, sub_zero]

/-- Off the corner little is lost. -/
lemma far_little {d : ℝ} (hd : 0 ≤ d) {q : ℝ} (hq : 1 ≤ q) : ∫ x, max x 0 ∂gaussianReal (-d) q.toNNReal⁻¹ ≤ Real.exp (-(q * (d ^ 2 / 2))) := by
  have q0 : 0 < q := by linarith
  have nz : q.toNNReal⁻¹ ≠ 0 := inv_ne_zero (Real.toNNReal_pos.2 q0).ne'
  have conv : ∀ m, Integrable (fun x => gaussianPDFReal m q.toNNReal⁻¹ x * max x 0) := fun m => by
    have := int_max m q.toNNReal⁻¹
    rw [gaussianReal_of_var_ne_zero _ nz, integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF _ _) (.of_forall fun x => gaussianPDF_lt_top)] at this
    simpa [toReal_gaussianPDF, smul_eq_mul] using this
  have zero : ∫ x, max x 0 ∂gaussianReal 0 q.toNNReal⁻¹ ≤ 1 := by
    have s := keys_bound go_fin go_keys (fun _ => zero_le_one) 0 (fun _ => q.toNNReal⁻¹) (fun _ => nz)
    rw [go_cert (by simp)] at s
    refine (by simpa using s : _ ≤ (√(max q 0))⁻¹).trans ?_
    rw [max_eq_left q0.le]; exact inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 hq)
  rw [integral_gaussianReal_eq_integral_smul nz] at zero ⊢
  simp only [smul_eq_mul] at zero ⊢
  calc ∫ x, gaussianPDFReal (-d) q.toNNReal⁻¹ x * max x 0 ≤ ∫ x, Real.exp (-(q * (d ^ 2 / 2))) * (gaussianPDFReal 0 q.toNNReal⁻¹ x * max x 0) := by
        refine integral_mono (conv _) ((conv 0).const_mul _) fun x => ?_
        simp only
        rcases le_or_gt x 0 with h | h
        · rw [max_eq_right h]; simp
        · rw [← mul_assoc]; refine mul_le_mul_of_nonneg_right ?_ (le_max_right _ _)
          rw [pdf_is _ q0, pdf_is _ q0, mul_left_comm, ← Real.exp_add]
          refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (Real.sqrt_nonneg _)
          have : 0 ≤ q * (d * x) := by positivity
          nlinarith
    _ = Real.exp (-(q * (d ^ 2 / 2))) * ∫ x, gaussianPDFReal 0 q.toNNReal⁻¹ x * max x 0 := integral_const_mul _ _
    _ ≤ _ := mul_le_of_le_one_right (Real.exp_pos _).le zero

/-- But something is. -/
lemma far_some {z : ℝ} (hz : 0 ≤ z) : 1 / 3 * Real.exp (-((z + 2) ^ 2 / 2)) ≤ ∫ x, max x 0 ∂gaussianReal (-z) 1 := by
  have t := BentBelief.tail_low (u := 1) one_ne_zero (x := z + 1) (by linarith)
  have mv' : gaussianReal 0 1 (Set.Ici (z + 1)) = gaussianReal (-z) 1 (Set.Ici 1) := by
    have : gaussianReal (-z) 1 = (gaussianReal 0 1).map (fun x => -z + x) := by rw [gaussianReal_map_const_add]; simp
    rw [this, Measure.map_apply (by fun_prop) measurableSet_Ici]; congr 1; ext x; simp only [Set.mem_Ici, Set.mem_preimage]; constructor <;> intro h <;> linarith
  rw [mv'] at t
  have low : (gaussianReal (-z) 1).real (Set.Ici 1) ≤ ∫ x, max x 0 ∂gaussianReal (-z) 1 := by
    rw [← integral_indicator_one measurableSet_Ici]
    refine integral_mono ((integrable_const (1 : ℝ)).indicator measurableSet_Ici) (int_max _ _) fun x => ?_
    simp only [Set.indicator, Set.mem_Ici, Pi.one_apply]
    split_ifs with h
    · exact h.trans (le_max_left _ _)
    · exact le_max_right _ _
  refine le_trans ?_ low
  have := (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).1 t
  refine le_trans ?_ this
  have : √(2 * Real.pi) ≤ 3 := by rw [Real.sqrt_le_left (by norm_num)]; linarith [Real.pi_lt_d2]
  have s0 : 0 < √(2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
  have : 1 / 3 ≤ (√(2 * Real.pi))⁻¹ := by rw [one_div]; exact inv_anti₀ s0 this
  rw [NNReal.coe_one, Real.sqrt_one, div_one, show z + 1 + 1 = z + 2 by ring]
  gcongr

/-- The number's belief: mean `z` off the corner to the side where to stay is best, `q` known. -/
def off (z : ℝ) : Unit → ℝ := fun _ => -z

lemma inv_real {q : ℝ} (_ : 0 < q) {w : ℝ≥0} (h : (w : ℝ) = q⁻¹) : w = q.toNNReal⁻¹ := by
  apply NNReal.coe_injective; rw [h, NNReal.coe_inv, Real.coe_toNNReal q (by linarith)]

/-- How much of what isn't known a telling of `T` takes off, with the mean `z` widths away: next to nothing till `T` is about `z ^ 2`. -/
lemma lump {z : ℝ} (T : ℝ≥0) (hT : 0 < T) : cert go (off z) (1 : Unit → ℝ≥0)⁻¹ - after go (off z) 1 (fun _ => T) ≤ √(1 + 1 / T) * Real.exp (-(z ^ 2 / (2 * T))) * ∫ x, max x 0 ∂gaussianReal (-z) 1 ∨ z < 0 := by
  rcases lt_or_ge z 0 with h | hz
  · exact .inr h
  refine .inl ?_
  have T0 : (0 : ℝ) < T := by exact_mod_cast hT
  have q0 : (0 : ℝ) < 1 + 1 / T := by positivity
  have g0 : go (off z) = 0 := by simp [go, off, hz]
  rw [after_is go_convex go_fin _ (fun _ => by simp), cert, g0, show ∀ a b : ℝ, a - 0 - (a - b) = b by intros; ring, go_hope]
  have w : mv (1 : Unit → ℝ≥0) (fun _ => T) () = (1 + 1 / (T : ℝ)).toNNReal⁻¹ := by
    refine inv_real q0 ?_
    have : (1 : ℝ≥0) + T ≠ 0 := by positivity
    simp only [mv, Pi.sub_apply, Pi.inv_apply, Pi.add_apply, Pi.one_apply, inv_one]
    rw [NNReal.coe_sub (inv_le_one_of_one_le₀ (le_add_of_nonneg_right zero_le))]; push_cast; field_simp; ring
  rw [w]
  obtain ⟨i, e⟩ := at_width (F := fun x => max x 0) (-z) (int_max _) one_pos q0
  have o : (1 : ℝ).toNNReal⁻¹ = 1 := by simp
  rw [o, div_one] at i e
  simp only [off]; rw [e, ← integral_const_mul]
  refine integral_mono i ((int_max _ _).const_mul _) fun x => ?_
  simp only; rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (Real.sqrt_nonneg _)
  rcases le_or_gt x 0 with h | h
  · rw [max_eq_right h]; simp
  · refine mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 ?_) (le_max_right _ _)
    have : z ^ 2 ≤ (x - -z) ^ 2 := by nlinarith
    rw [show (1 - (1 + 1 / (T : ℝ))) * ((x - -z) ^ 2 / 2) = -((x - -z) ^ 2 / (2 * T)) by field_simp; ring]
    gcongr

/-- **While `episodes · cert` is under `z ^ 2 / 4` no telling is worth its price to the line.** -/
lemma sit {z : ℝ} (hz : 1 ≤ z) {E : ℕ} (hE : E * ∫ x, max x 0 ∂gaussianReal (-z) 1 ≤ z ^ 2 / 4) (t : Unit → ℝ≥0) (ht : t ≠ 0) :
    E * cert go (off z) (1 : Unit → ℝ≥0)⁻¹ < t () + E * after go (off z) 1 t := by
  have hT : 0 < t () := pos_iff_ne_zero.2 fun h => ht (funext fun _ => h)
  have T0 : (0 : ℝ) < t () := by exact_mod_cast hT
  have h := (lump (z := z) (t ()) hT).resolve_right (by linarith)
  rw [show (fun _ => t ()) = t from rfl] at h
  set c := ∫ x, max x 0 ∂gaussianReal (-z) 1
  set y : ℝ := z ^ 2 / (2 * t ()) with hy
  have y0 : 0 < y := by positivity
  have z2 : 1 ≤ z ^ 2 := one_le_pow₀ hz
  have r : √(1 + 1 / (t () : ℝ)) ≤ 1 + y := by
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    have : 1 / (t () : ℝ) ≤ 2 * y := by rw [hy, show 2 * (z ^ 2 / (2 * (t () : ℝ))) = z ^ 2 / t () by field_simp]; gcongr
    nlinarith [sq_nonneg y]
  have ex := Real.quadratic_le_exp_of_nonneg y0.le
  have e1 : Real.exp (-y) * Real.exp y = 1 := by rw [← Real.exp_add]; simp
  have big : (1 + y) * Real.exp (-y) * (z ^ 2 / 4) < t () := by
    have : z ^ 2 / 4 = y / 2 * t () := by rw [hy]; field_simp; ring
    rw [this, ← mul_assoc]
    refine mul_lt_of_lt_one_left T0 ?_
    calc (1 + y) * Real.exp (-y) * (y / 2) = Real.exp (-y) * (y / 2 + y ^ 2 / 2) := by ring
      _ < Real.exp (-y) * Real.exp y := mul_lt_mul_of_pos_left (by linarith) (Real.exp_pos _)
      _ = 1 := e1
  have : (E : ℝ) * (cert go (off z) (1 : Unit → ℝ≥0)⁻¹ - after go (off z) 1 t) ≤ (1 + y) * Real.exp (-y) * (z ^ 2 / 4) := by
    have c0 : 0 ≤ c := integral_nonneg fun _ => le_max_right _ _
    calc (E : ℝ) * (cert go (off z) (1 : Unit → ℝ≥0)⁻¹ - after go (off z) 1 t) ≤ E * ((1 + y) * Real.exp (-y) * c) := by
          refine mul_le_mul_of_nonneg_left (h.trans ?_) (Nat.cast_nonneg _); gcongr
      _ = (1 + y) * Real.exp (-y) * (E * c) := by ring
      _ ≤ _ := by gcongr
  linarith

/-- To ask nothing, for ever. -/
def none : ∀ n, Plan Unit n
  | 0 => PUnit.unit
  | n + 1 => (0, fun _ => none n)

lemma none_loses (n : ℕ) (m p) : lose go 1 n (none n) m p = n * ENNReal.ofReal (cert go m p⁻¹) := by
  induction n generalizing m with
  | zero => simp [lose]
  | succ n ih => rw [asks_none _ _ rfl, none, ih]; push_cast; ring

/-- So the line asks nothing for all of that time; and to do so is a line. -/
lemma sits {z : ℝ} (hz : 1 ≤ z) {N : ℕ} (hN : N * ∫ x, max x 0 ∂gaussianReal (-z) 1 ≤ z ^ 2 / 4) :
    ∀ n e (s : Plan Unit n), e + n ≤ N → Line go 1 (fun _ => Set.univ) n e s (off z) 1 → lose go 1 n s (off z) 1 = n * ENNReal.ofReal (cert go (off z) (1 : Unit → ℝ≥0)⁻¹) := by
  intro n
  induction n with
  | zero => intro e s _ _; simp [lose]
  | succ n ih =>
    intro e s hn ⟨_, h2, h3⟩
    have z0 : s.1 = 0 := by
      by_contra h
      have h1 := sit hz (E := e + 1) ((mul_le_mul_of_nonneg_right (by exact_mod_cast (by omega : e + 1 ≤ N)) (integral_nonneg fun _ => le_max_right _ _)).trans hN) s.1 h
      have h4 := h2 0 trivial
      rw [after_none] at h4
      simp only [univ_unique, sum_singleton, Pi.one_apply, one_mul, Pi.zero_apply, NNReal.coe_zero, zero_add] at h4
      exact absurd h4 (not_le.2 (by simpa using h1))
    rw [z0, mv_none, law_none, ae_dirac_eq, add_zero] at h3
    have h5 : Line go 1 (fun _ => Set.univ) n (e + 1) (s.2 (off z)) (off z) 1 := h3
    rw [asks_none _ s z0, ih (e + 1) _ (by omega) h5]; push_cast; ring

lemma none_line {z : ℝ} (hz : 1 ≤ z) {N : ℕ} (hN : N * ∫ x, max x 0 ∂gaussianReal (-z) 1 ≤ z ^ 2 / 4) : ∀ n e, e + n ≤ N → Line go 1 (fun _ => Set.univ) n e (none n) (off z) 1 := by
  intro n
  induction n with
  | zero => intro e _; trivial
  | succ n ih =>
    intro e hn
    refine ⟨trivial, fun t _ => ?_, ?_⟩
    · rcases eq_or_ne t 0 with rfl | h
      · exact le_rfl
      have h1 := sit hz (E := e + 1) ((mul_le_mul_of_nonneg_right (by exact_mod_cast (by omega : e + 1 ≤ N)) (integral_nonneg fun _ => le_max_right _ _)).trans hN) t h
      simp only [none]; rw [after_none]; simpa using h1.le
    · simp only [none]; rw [mv_none, law_none, ae_dirac_eq, add_zero]; exact ih (e + 1) (by omega)

/-- With the mean `z` widths off, `T` told leaves no more than `exp (- z ^ 2 / 2) / (1 + T)`. -/
lemma left_far (z : ℝ) (T : ℝ≥0) : after go (off z) 1 (fun _ => T) ≤ (1 + T : ℝ)⁻¹ * Real.exp (-(z ^ 2 / 2)) := by
  have T1 : (1 : ℝ) ≤ 1 + T := le_add_of_nonneg_right T.2
  set w : ℝ := (1 + T : ℝ)⁻¹ with hw
  have w0 : 0 < w := by positivity
  have w1 : w ≤ 1 := inv_le_one_of_one_le₀ T1
  set r := √(1 - w) with hr
  have r2 : r ^ 2 = 1 - w := Real.sq_sqrt (by linarith)
  have r0 : 0 ≤ r := Real.sqrt_nonneg _
  have r1 : r ≤ 1 := by rw [hr]; exact Real.sqrt_le_one.2 (by linarith)
  have rw' : 1 - r ≤ w := by nlinarith
  rw [after_is go_convex go_fin _ (fun _ => by simp), go_hope, go_hope]
  have o : (1 : Unit → ℝ≥0)⁻¹ () = 1 := by simp
  have v : mv (1 : Unit → ℝ≥0) (fun _ => T) () = ByDirection.sq r * 1 := by
    apply NNReal.coe_injective
    simp only [mv, Pi.sub_apply, Pi.inv_apply, Pi.add_apply, Pi.one_apply, inv_one]
    rw [NNReal.coe_sub (inv_le_one_of_one_le₀ (le_add_of_nonneg_right zero_le))]; push_cast; rw [sq_coe, r2, hw]; ring
  have mp : gaussianReal (-z) (ByDirection.sq r * 1) = (gaussianReal (-z) 1).map (fun x => (-z + r * z) + r * x) := by
    have h1 := gaussianReal_map_const_mul (μ := -z) (v := 1) r
    have h2 := gaussianReal_map_const_add (μ := r * -z) (v := ByDirection.sq r * 1) (-z + r * z)
    rw [show r * -z + (-z + r * z) = -z by ring] at h2
    have h3 : (gaussianReal (-z) 1).map (fun x => r * x) = gaussianReal (r * -z) (ByDirection.sq r * 1) := h1
    rw [← h2, ← h3, Measure.map_map (by fun_prop) (by fun_prop)]; rfl
  rw [o, v]; simp only [off]
  have im := int_max (-z) (ByDirection.sq r * 1)
  rw [mp] at im ⊢
  rw [integral_map (by fun_prop) (by fun_prop)]
  have im' := im.comp_measurable (by fun_prop : Measurable fun x : ℝ => (-z + r * z) + r * x)
  have ab := BentBelief.above (-z) 0 (w := 1) one_ne_zero
  have pd : gaussianPDFReal (-z) 1 0 ≤ Real.exp (-(z ^ 2 / 2)) := by
    rw [gaussianPDFReal]; simp only [NNReal.coe_one, mul_one, sub_neg_eq_add, zero_add]
    rw [neg_div]
    refine mul_le_of_le_one_left (Real.exp_pos _).le (inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 ?_)); linarith [Real.pi_gt_three]
  simp only [Function.comp_def] at im'
  rw [← integral_sub (int_max _ _) im']
  calc ∫ x, (max x 0 - max (-z + r * z + r * x) 0) ∂gaussianReal (-z) 1 ≤ ∫ x, (1 - r) * (if 0 < x then x - -z else 0) ∂gaussianReal (-z) 1 := by
        refine integral_mono ((int_max _ _).sub im') (Integrable.const_mul ?_ _) fun x => ?_
        · have := ((Adapting.int_id (-z) 1).sub (integrable_const (-z))).indicator (measurableSet_Ioi (a := (0 : ℝ)))
          exact this.congr (.of_forall fun x => by simp [Set.indicator])
        · simp only
          split_ifs with h
          · rw [max_eq_left h.le]; have := le_max_left (-z + r * z + r * x) 0; nlinarith
          · rw [max_eq_right (not_lt.1 h)]; have := le_max_right (-z + r * z + r * x) 0; linarith
    _ = (1 - r) * gaussianPDFReal (-z) 1 0 := by rw [integral_const_mul, ab]; simp
    _ ≤ w * Real.exp (-(z ^ 2 / 2)) := mul_le_mul rw' pd (gaussianPDFReal_nonneg _ _ _) w0.le

/-- The rival: one telling; then a big one only where the answer brought the mean a quarter nearer; then none. -/
noncomputable def rival (z : ℝ) (T : ℝ≥0) (n : ℕ) : Plan Unit (n + 2) := (1, fun y => ((if -(3 * z / 4) ≤ y () then fun _ => T else 0), fun _ => none n))

lemma rival_loses {z : ℝ} (hz : 0 < z) (T : ℝ≥0) (n : ℕ) :
    lose go 1 (n + 2) (rival z T n) (off z) 1 ≤ ENNReal.ofReal (1 + 2 * Real.exp (-(z ^ 2 / 2)) + T * Real.exp (-(z ^ 2 / 16)) + n * Real.exp (-(9 * z ^ 2 / 16)) + n * ((1 + (1 + T) : ℝ)⁻¹ * Real.exp (-(z ^ 2 / 2)))) := by
  have two : (1 + 1 : Unit → ℝ≥0) = fun _ => 2 := by funext; simp only [Pi.add_apply, Pi.one_apply]; norm_num
  have c0 : cert go (off z) (1 : Unit → ℝ≥0)⁻¹ ≤ Real.exp (-(z ^ 2 / 2)) := by
    rw [go_cert (by simp [off, hz.le])]; have := far_little hz.le (q := 1) le_rfl; simpa [off] using this
  have at1 : after go (off z) 1 1 ≤ Real.exp (-(z ^ 2 / 2)) := by
    refine le_trans ?_ c0
    have := cert_nonneg go_convex go_fin (off z) (mv 1 1)
    rw [after_is go_convex go_fin _ (fun _ => by simp)]; simp only [cert] at this ⊢; linarith
  set near : Set (Unit → ℝ) := {y | -(3 * z / 4) ≤ y ()} with hnear
  have nm : MeasurableSet near := measurableSet_le measurable_const (measurable_pi_apply ())
  have tail : law (off z) (mv 1 1) near ≤ ENNReal.ofReal (Real.exp (-(z ^ 2 / 16))) := by
    have v : mv (1 : Unit → ℝ≥0) 1 () = 1 / 2 := by
      apply NNReal.coe_injective
      simp only [mv, Pi.sub_apply, Pi.inv_apply, Pi.add_apply, Pi.one_apply, inv_one]
      rw [NNReal.coe_sub (inv_le_one_of_one_le₀ (le_add_of_nonneg_right zero_le))]; push_cast; norm_num
    have e : law (off z) (mv 1 1) near = gaussianReal 0 (1 / 2) (Set.Ici (z / 4)) := by
      have mp := (measurePreserving_eval (fun i => gaussianReal (off z i) (mv (1 : Unit → ℝ≥0) 1 i)) ()).measure_preimage (s := Set.Ici (-(3 * z / 4))) measurableSet_Ici.nullMeasurableSet
      rw [law, show near = Function.eval () ⁻¹' Set.Ici (-(3 * z / 4)) from rfl, mp, v]
      have : gaussianReal (-z) (1 / 2) = (gaussianReal 0 (1 / 2)).map (fun x => -z + x) := by rw [gaussianReal_map_const_add]; simp
      rw [off, this, Measure.map_apply (by fun_prop) measurableSet_Ici]; congr 1; ext x; simp only [Set.mem_Ici, Set.mem_preimage]; constructor <;> intro h <;> linarith
    rw [e]; refine (BentBelief.tail_up (by norm_num) (by positivity)).trans (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 (le_of_eq ?_))); push_cast; ring
  have le1 : ∀ m p t, 0 ≤ after go m p t := fun m p t => after_nonneg go_convex go_fin m p t
  have point : ∀ y : Unit → ℝ, lose go 1 (n + 1) ((rival z T n).2 y) y (1 + 1) ≤
      near.indicator (fun _ => (T : ℝ≥0∞)) y + ENNReal.ofReal (cert go y (1 + 1 : Unit → ℝ≥0)⁻¹) + (n * ENNReal.ofReal (Real.exp (-(9 * z ^ 2 / 16))) + n * ∫⁻ x, ENNReal.ofReal (cert go x (1 + 1 + fun _ => T : Unit → ℝ≥0)⁻¹) ∂law y (mv (1 + 1) fun _ => T)) := by
    intro y
    have cy := cert_nonneg go_convex go_fin y (1 + 1 : Unit → ℝ≥0)⁻¹
    by_cases h : -(3 * z / 4) ≤ y ()
    · have hh : y ∈ near := h
      simp only [rival, lose, ite_eq_left h, none_loses]
      rw [Set.indicator_of_mem hh, lintegral_const_mul' _ _ (by simp), ENNReal.ofReal_add (sum_nonneg fun i _ => by simp) cy]
      gcongr
      · simp
      · exact le_add_self
    · have hh : y ∉ near := h
      have hs : ((rival z T n).2 y).1 = 0 := by simp only [rival, ite_eq_right h]
      rw [asks_none _ _ hs, Set.indicator_of_notMem hh, zero_add]
      simp only [rival, none_loses]
      gcongr
      refine le_add_right (mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _)
      push Not at h
      rw [go_cert (by linarith)]
      have := far_little (d := -y ()) (by linarith) (q := 2) (by norm_num)
      rw [neg_neg] at this
      rw [two]; simp only [Pi.inv_apply]
      refine (le_of_eq_of_le (by congr 2) this).trans (Real.exp_le_exp.2 ?_)
      nlinarith
  have tower : ∫⁻ y, ∫⁻ x, ENNReal.ofReal (cert go x (1 + 1 + fun _ => T : Unit → ℝ≥0)⁻¹) ∂law y (mv (1 + 1) fun _ => T) ∂law (off z) (mv 1 1) = ENNReal.ofReal (after go (off z) 1 (fun _ => 1 + T)) := by
    rw [flow (cert_meas go_convex go_fin _), ← after_lint go_convex go_fin]
    have a : (1 + 1 + fun _ => T : Unit → ℝ≥0) = 1 + fun _ => 1 + T := by rw [add_assoc]; rfl
    have b : mv (1 : Unit → ℝ≥0) 1 + mv (1 + 1) (fun _ => T) = mv 1 (fun _ => 1 + T) := by
      funext i
      simp only [mv, Pi.sub_apply, Pi.inv_apply, Pi.add_apply, Pi.one_apply]
      rw [← add_assoc, tsub_add_tsub_cancel]
      · exact inv_anti₀ one_pos (by norm_num)
      · exact inv_anti₀ (by norm_num) (le_add_of_nonneg_right zero_le)
    rw [a, b]
  have lf := left_far z (1 + T)
  push_cast at lf
  have m1 : Measurable fun y : Unit → ℝ => ENNReal.ofReal (cert go y (1 + 1 : Unit → ℝ≥0)⁻¹) := cert_meas go_convex go_fin _
  have int : ∫⁻ y, lose go 1 (n + 1) ((rival z T n).2 y) y (1 + 1) ∂law (off z) (mv 1 1) ≤ T * ENNReal.ofReal (Real.exp (-(z ^ 2 / 16))) + ENNReal.ofReal (Real.exp (-(z ^ 2 / 2))) + (n * ENNReal.ofReal (Real.exp (-(9 * z ^ 2 / 16))) + n * ENNReal.ofReal ((1 + (1 + T) : ℝ)⁻¹ * Real.exp (-(z ^ 2 / 2)))) := by
    refine (lintegral_mono point).trans ?_
    rw [lintegral_add_left (f := fun y => near.indicator (fun _ => (T : ℝ≥0∞)) y + ENNReal.ofReal (cert go y (1 + 1 : Unit → ℝ≥0)⁻¹)) ((measurable_const.indicator nm).add m1), lintegral_add_left (measurable_const.indicator nm), lintegral_add_left measurable_const, lintegral_const_mul' _ (fun y => ∫⁻ x, ENNReal.ofReal (cert go x (1 + 1 + fun _ => T : Unit → ℝ≥0)⁻¹) ∂law y (mv (1 + 1) fun _ => T)) (by simp), tower,
      lintegral_indicator_const nm, after_lint go_convex go_fin, lintegral_const, measure_univ, mul_one]
    gcongr
  have fst : lose go 1 (n + 2) (rival z T n) (off z) 1 = ENNReal.ofReal (∑ i : Unit, (1 : Unit → ℝ) i * ((1 : Unit → ℝ≥0) i : ℝ) + cert go (off z) (1 : Unit → ℝ≥0)⁻¹) + ∫⁻ y, lose go 1 (n + 1) ((rival z T n).2 y) y (1 + 1) ∂law (off z) (mv 1 1) := rfl
  rw [fst]
  refine (add_le_add (ENNReal.ofReal_le_ofReal (q := 1 + Real.exp (-(z ^ 2 / 2))) (by simpa using c0)) int).trans (le_of_eq ?_)
  rw [← ENNReal.ofReal_natCast n, ← ENNReal.ofReal_coe_nnreal (p := T)]
  have ti : 0 ≤ (1 + (1 + T) : ℝ)⁻¹ := by positivity
  rw [← ENNReal.ofReal_mul (p := (T : ℝ)) T.2, ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_mul (Nat.cast_nonneg _), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
  congr 1; ring

/-- **Off the corner no number does for the line.** To go or to stay; one is told, a telling costs one, and the mean is `z` widths to the side of staying. For a life of `N`, with `log N ≤ z ^ 2`, the line asks nothing and loses at least `z ^ 2 / 30` times as much as one that asks once and then again only where the answer brought the mean nearer. So its factor is at least `log N / 30`. -/
theorem waits {z : ℝ} (hz : 100 ≤ z) : ∃ N : ℕ, 0 < N ∧ Real.log N ≤ z ^ 2 ∧ (∃ s, Line go 1 (fun _ => Set.univ) N 0 s (off z) 1) ∧
    ∃ s' : Plan Unit N, ∀ s, Line go 1 (fun _ => Set.univ) N 0 s (off z) 1 → ENNReal.ofReal (z ^ 2 / 30) * lose go 1 N s' (off z) 1 ≤ lose go 1 N s (off z) 1 := by
  have hz0 : 0 < z := by linarith
  have cz : cert go (off z) (1 : Unit → ℝ≥0)⁻¹ = ∫ x, max x 0 ∂gaussianReal (-z) 1 := by rw [go_cert (by simp [off, hz0.le])]; simp [off]
  set c := ∫ x, max x 0 ∂gaussianReal (-z) 1 with hc
  have lo : 1 / 3 * Real.exp (-((z + 2) ^ 2 / 2)) ≤ c := far_some hz0.le
  have c0 : 0 < c := lt_of_lt_of_le (by positivity) lo
  have c1 : c ≤ 1 := by
    have := far_little hz0.le (q := 1) le_rfl
    rw [show (1 : ℝ).toNNReal⁻¹ = 1 by simp] at this
    exact this.trans (Real.exp_le_one_iff.2 (by nlinarith))
  set X := z ^ 2 / (4 * c) with hX
  have Xc : X * c = z ^ 2 / 4 := by rw [hX]; field_simp
  have z4 : 2500 ≤ z ^ 2 / 4 := by nlinarith
  have X2 : 2 ≤ X := by by_contra h; push Not at h; nlinarith
  set N := ⌊X⌋₊ with hN
  have N2 : 2 ≤ N := Nat.le_floor (by exact_mod_cast X2)
  have Nle : (N : ℝ) ≤ X := Nat.floor_le (by linarith)
  have Nge : X - 1 ≤ N := by have := Nat.lt_floor_add_one X; linarith
  have Nc : N * c ≤ z ^ 2 / 4 := (mul_le_mul_of_nonneg_right Nle c0.le).trans Xc.le
  have zq : z ^ 2 ≤ 2 * Real.exp z := by have := Real.quadratic_le_exp_of_nonneg hz0.le; nlinarith
  have NX : (N : ℝ) ≤ 2 * Real.exp (z ^ 2 / 2 + 3 * z + 2) := by
    refine Nle.trans ?_
    rw [hX, div_le_iff₀ (by positivity)]
    have e : Real.exp (z ^ 2 / 2 + 3 * z + 2) * Real.exp (-((z + 2) ^ 2 / 2)) = Real.exp z := by rw [← Real.exp_add]; congr 1; ring
    have := mul_le_mul_of_nonneg_left lo (Real.exp_pos (z ^ 2 / 2 + 3 * z + 2)).le
    nlinarith
  have e1 : 2 ≤ Real.exp 1 := by have := Real.add_one_le_exp (1 : ℝ); linarith
  have two : ∀ {x : ℝ}, x ≤ -1 → 2 * Real.exp x ≤ 1 := fun {x} hx => by
    calc 2 * Real.exp x ≤ Real.exp 1 * Real.exp x := by gcongr
      _ = Real.exp (1 + x) := (Real.exp_add _ _).symm
      _ ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  refine ⟨N, by omega, ?_, ?_, ?_⟩
  · rw [Real.log_le_iff_le_exp (by exact_mod_cast (by omega : 0 < N))]
    have := two (x := z ^ 2 / 2 + 3 * z + 2 - z ^ 2) (by nlinarith)
    rw [Real.exp_sub, ← mul_div_assoc, div_le_one (Real.exp_pos _)] at this
    exact NX.trans this
  · exact ⟨_, none_line (by linarith) Nc N 0 (by omega)⟩
  · obtain ⟨n, hn⟩ : ∃ n, N = n + 2 := ⟨N - 2, by omega⟩
    have nN : (n : ℝ) ≤ N := by rw [hn]; push_cast; linarith
    have line : ∀ s, Line go 1 (fun _ => Set.univ) N 0 s (off z) 1 → lose go 1 N s (off z) 1 = N * ENNReal.ofReal c := fun s hs => by
      rw [sits (by linarith) Nc N 0 s (by omega) hs, cz]
    set T : ℝ≥0 := ⟨Real.exp (4 * z), (Real.exp_pos _).le⟩ with hT
    have Tc : (T : ℝ) = Real.exp (4 * z) := rfl
    have r := rival_loses hz0 T n
    have six : 1 + 2 * Real.exp (-(z ^ 2 / 2)) + T * Real.exp (-(z ^ 2 / 16)) + n * Real.exp (-(9 * z ^ 2 / 16)) + n * ((1 + (1 + T) : ℝ)⁻¹ * Real.exp (-(z ^ 2 / 2))) ≤ 6 := by
      have a1 := two (x := -(z ^ 2 / 2)) (by nlinarith)
      have a2 : T * Real.exp (-(z ^ 2 / 16)) ≤ 1 := by rw [Tc, ← Real.exp_add]; exact Real.exp_le_one_iff.2 (by nlinarith)
      have a3 : n * Real.exp (-(9 * z ^ 2 / 16)) ≤ 1 := by
        refine le_trans (mul_le_mul_of_nonneg_right (nN.trans NX) (Real.exp_pos _).le) ?_
        rw [mul_assoc, ← Real.exp_add]; exact two (by nlinarith)
      have a4 : n * ((1 + (1 + T) : ℝ)⁻¹ * Real.exp (-(z ^ 2 / 2))) ≤ 1 := by
        have : (1 + (1 + T) : ℝ)⁻¹ ≤ Real.exp (-(4 * z)) := by rw [Real.exp_neg, ← Tc]; exact inv_anti₀ (by rw [Tc]; positivity) (by linarith)
        refine le_trans (mul_le_mul (nN.trans NX) (mul_le_mul_of_nonneg_right this (Real.exp_pos _).le) (by positivity) (by positivity)) ?_
        rw [mul_assoc, ← Real.exp_add, ← Real.exp_add]; exact two (by linarith)
      linarith
    clear_value N
    subst hn
    refine ⟨rival z T n, fun s hs => ?_⟩
    rw [line s hs, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    calc ENNReal.ofReal (z ^ 2 / 30) * lose go 1 (n + 2) (rival z T n) (off z) 1 ≤ ENNReal.ofReal (z ^ 2 / 30) * ENNReal.ofReal 6 := by gcongr; exact r.trans (ENNReal.ofReal_le_ofReal six)
      _ = ENNReal.ofReal (z ^ 2 / 30 * 6) := (ENNReal.ofReal_mul (by positivity)).symm
      _ ≤ _ := ENNReal.ofReal_le_ofReal (by
        have := mul_le_mul_of_nonneg_right Nge c0.le
        nlinarith)

end OneLineCorners
end Bamdp

#print axioms Bamdp.OneLineCorners.twice
#print axioms Bamdp.OneLineCorners.line_within
#print axioms Bamdp.OneLineCorners.half_off
#print axioms Bamdp.OneLineCorners.far_log
#print axioms Bamdp.OneLineCorners.life_within
#print axioms Bamdp.OneLineCorners.one_number
#print axioms Bamdp.OneLineCorners.evenly
#print axioms Bamdp.OneLineCorners.waits
