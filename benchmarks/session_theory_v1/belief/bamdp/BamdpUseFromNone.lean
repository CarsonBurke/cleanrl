import BamdpLookingEnds

/-!
# From fresh draws AND no use at all: looking finds a course before it is gone

`BamdpFromFresh` has use already reading the news. Here it starts at nought. At first looking then only costs, whatever course it takes, and leaning on earlier draws only costs more. Does the size of the draws outlast that?

Acts as in `BamdpFromFresh`: a size `e^l` times each draw and what leans on it. `c` the use, news worth `1 - (1 - c)²` of what it could be. All three follow the slope of the return, `l` at `r`, `c` at `ρ`. Time is counted in what the size has summed to, so a small size makes a slow clock.

* `takes_hold`: let `λ` be the most the body makes of a course over the turns that lean on draw `k`, `a < λ` so it would pay once used in full, `k₀ > 0` how the draw itself goes with it, `Q₀` what a draw shows whose leans show nothing, `d` the price of a life of fresh draws at size one. Then `l` never falls by more than `r d U`, and from `U` on looking doesn't cost more than it brings, for good, `U = log (2λ/(λ - a)) / (2 ρ Q₀) + log (1 + 2 (λ - a) d / k₀²) / (2 (λ - a))`: the time to learn the use, and the time for the course to grow.
* `never_against`: though all that is seen of the course at first is its price, the pull along it never turns against it: use comes first by as much as is needed.

**Reading.** Looking, using and leaning can all start with only fresh draws to go by, at once, no order set. What saves it: the draws' own part keeps showing something, so use is learned at a pace that doesn't die with the leans.

By the reader, in 12 cases with a like bound it was never broken, falls .09 to 7.02 beside .66 to 30.1: three to eight times too much.

## Limits

* There must be a draw that shows something while nothing that leans on it does. Where news is worth the turns left to use it, the last draw shows nothing and an earlier one has to serve. With a draw whose leans show, this isn't covered.
* `U` is in summed size, not turns. As the size never falls below its floor, it is reached after at most `U` over the least size.
* One size shared by all draws is structure put in. It can die where a size for each draw lives, near the edge of paying (the reader: `a / b` 156 to 169 in a body that keeps all, 20 turns).
* The flow is in how acts lean on DRAWS. A network that leans on its past ACTS moves other numbers; the acts it can come to are the same, the path isn't. In the reader's 8 cases it fell less.
* One use for all news. Exact slopes: noise at the bottom of a fall is `BamdpNoisySlope`, not joined to this. A fall by a factor `e^{-7}` is a lot to come back from in practice.
* The use reads the news directly. Writing it to a memory first makes more links in a row, and falls that grow much faster (THEORY.md).
-/

namespace Bamdp
namespace UseFromNone

open Finset Matrix HangTogether

section sum
variable {l E E' c Q x : ℝ → ℝ} {r ρ a lam k d Q0 : ℝ}

/-- The pull along a course: `x` how far it is leant on, `c` the use. -/
def along (a lam k c x : ℝ) : ℝ := (1 - (1 - c) ^ 2) * (lam * x + k) - a * x

theorem along_deriv (dc : ∀ t, 0 ≤ t → HasDerivAt c (ρ * (1 - c t) * Q t) t) (dx : ∀ t, 0 ≤ t → HasDerivAt x (2 * along a lam k (c t) (x t)) t) {t : ℝ} (t0 : 0 ≤ t) :
    HasDerivAt (fun s => along a lam k (c s) (x s)) (2 * ρ * (1 - c t) ^ 2 * Q t * (lam * x t + k) + 2 * ((1 - (1 - c t) ^ 2) * lam - a) * along a lam k (c t) (x t)) t := by
  have h := ((((dc t t0).const_sub 1).pow 2).const_sub 1).mul (((dx t t0).const_mul lam).add_const k) |>.sub ((dx t t0).const_mul a)
  convert h using 1
  · rfl
  · simp only [Pi.pow_apply]; norm_num; ring

/-- What use still lacks dies off. -/
theorem lacks (ρ0 : 0 ≤ ρ) (dc : ∀ t, 0 ≤ t → HasDerivAt c (ρ * (1 - c t) * Q t) t) (hQ : ∀ t, 0 ≤ t → Q0 ≤ Q t) (c0 : c 0 = 0) {t : ℝ} (t0 : 0 ≤ t) : (1 - c t) ^ 2 ≤ Real.exp (-(2 * ρ * Q0 * t)) := by
  have h := OffTheEdge.stays (f := fun s => -((1 - c s) ^ 2 * Real.exp (2 * ρ * Q0 * s))) (m := -1) (fun s hs => ((((dc s hs).const_sub 1).pow 2).mul (((hasDerivAt_id s).const_mul (2 * ρ * Q0)).exp)).neg) (by simp [c0]) (fun s hs _ => by
    have : 0 ≤ 2 * ρ * (Q s - Q0) * (1 - c s) ^ 2 * Real.exp (2 * ρ * Q0 * s) := by
      have := hQ s hs
      have : 0 ≤ Q s - Q0 := by linarith
      positivity
    simp only [Pi.pow_apply, id_eq, mul_one]
    norm_num
    linarith) t0
  have h' : (1 - c t) ^ 2 * Real.exp (2 * ρ * Q0 * t) ≤ 1 := by linarith
  rw [Real.exp_neg, ← one_div, le_div_iff₀ (Real.exp_pos _)]
  exact h'

/-- **The pull along the course never turns against it**, though at first all that is seen of it is its price. -/
theorem never_against (ρ0 : 0 ≤ ρ) (lam0 : 0 < lam) (a0 : 0 ≤ a) (k0 : 0 < k) (dc : ∀ t, 0 ≤ t → HasDerivAt c (ρ * (1 - c t) * Q t) t) (Q00 : 0 ≤ Q0) (hQ : ∀ t, 0 ≤ t → Q0 ≤ Q t) (c0 : c 0 = 0)
    (dx : ∀ t, 0 ≤ t → HasDerivAt x (2 * along a lam k (c t) (x t)) t) (x0 : x 0 = 0) {t : ℝ} (t0 : 0 ≤ t) : 0 ≤ along a lam k (c t) (x t) ∧ 0 ≤ x t := by
  -- while what is seen of it stays on the right side
  have step : ∀ T, 0 ≤ T → (∀ s ∈ Set.Icc 0 T, 0 ≤ lam * x s + k) → ∀ s ∈ Set.Icc 0 T, 0 ≤ along a lam k (c s) (x s) := fun T _ good s hs => by
    have h := AllThree.stays (f := fun y => along a lam k (c y) (x y) * Real.exp (-(2 * lam * y))) (m := 0) (fun y hy => (along_deriv dc dx hy.1).mul (((hasDerivAt_id y).const_mul (2 * lam)).neg.exp)) (by simp [along, c0, x0]) (fun y hy neg => by
      have p := Real.exp_pos (-(2 * lam * y))
      have v0 : along a lam k (c y) (x y) < 0 := by
        by_contra! h; exact absurd neg (not_lt.2 (mul_nonneg h p.le))
      have q := good y hy
      have g : 0 ≤ Q y := Q00.trans (hQ y hy.1)
      have e1 : 0 ≤ 2 * ρ * (1 - c y) ^ 2 * Q y * (lam * x y + k) := by positivity
      have e2 : 0 ≤ (2 * (lam * (1 - c y) ^ 2) + 2 * a) * -along a lam k (c y) (x y) := mul_nonneg (by positivity) (by linarith)
      have e3 := mul_nonneg (show 0 ≤ 2 * ρ * (1 - c y) ^ 2 * Q y * (lam * x y + k) + (2 * (lam * (1 - c y) ^ 2) + 2 * a) * -along a lam k (c y) (x y) by linarith) p.le
      simp only [Pi.neg_apply, id_eq, mul_one]
      linarith) hs
    exact nonneg_of_mul_nonneg_left h (Real.exp_pos _)
  have good : ∀ s, 0 ≤ s → k / 2 ≤ lam * x s + k := fun s hs => by
    by_contra! low
    have cont : ContinuousOn (fun y => lam * x y + k) (Set.Icc 0 s) := fun y hy => (((dx y hy.1).const_mul lam).add_const k).continuousAt.continuousWithinAt
    have comp : IsCompact (Set.Icc 0 s ∩ (fun y => lam * x y + k) ⁻¹' Set.Iic (k / 2)) := isCompact_Icc.of_isClosed_subset (cont.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Iic) Set.inter_subset_left
    obtain ⟨T, ⟨hT, bad⟩, first⟩ := comp.exists_isLeast ⟨s, ⟨hs, le_rfl⟩, low.le⟩
    have before : ∀ y ∈ Set.Ico 0 T, 0 ≤ lam * x y + k := fun y hy => by
      by_contra! h
      exact absurd (first ⟨⟨hy.1, hy.2.le.trans hT.2⟩, show lam * x y + k ≤ k / 2 by linarith⟩) (not_le.2 hy.2)
    have up := AllThree.stays (f := fun y => lam * x y + k) (m := k) (T := T) (fun y hy => ((dx y hy.1).const_mul lam).add_const k) (by simp [x0]) (fun y hy _ => by
      rcases eq_or_lt_of_le hy.2 with rfl | lt
      · -- at the end itself, by continuity from before
        have cv : ContinuousWithinAt (fun z => along a lam k (c z) (x z)) (Set.Iio y) y := (along_deriv dc dx hy.1).continuousAt.continuousWithinAt
        rcases eq_or_lt_of_le hy.1 with h0 | pos
        · rw [← h0]; simp [along, c0, x0]
        have : 0 ≤ along a lam k (c y) (x y) := by
          refine ge_of_tendsto cv ?_
          filter_upwards [Ioo_mem_nhdsLT pos] with z hz
          exact step z hz.1.le (fun w hw => before w ⟨hw.1, hw.2.trans_lt hz.2⟩) z ⟨hz.1.le, le_rfl⟩
        positivity
      · have := step y hy.1 (fun w hw => before w ⟨hw.1, hw.2.trans_lt lt⟩) y ⟨hy.1, le_rfl⟩
        positivity) ⟨hT.1, le_rfl⟩
    have bad' : lam * x T + k ≤ k / 2 := bad
    linarith
  have v : ∀ s, 0 ≤ s → 0 ≤ along a lam k (c s) (x s) := fun s hs => step s hs (fun y hy => by linarith [good y hy.1]) s ⟨hs, le_rfl⟩
  exact ⟨v t t0, OffTheEdge.stays dx x0.ge (fun s hs _ => by have := v s hs; positivity) t0⟩

/-- How much must be shown before looking brings something. -/
noncomputable def until_pays (ρ a lam k d Q0 : ℝ) : ℝ := Real.log (2 * lam / (lam - a)) / (2 * ρ * Q0) + Real.log (1 + 2 * (lam - a) * d / k ^ 2) / (2 * (lam - a))

/-- **By then it brings something, and for good.** -/
theorem pays (ρ0 : 0 < ρ) (a0 : 0 ≤ a) (pays : a < lam) (k0 : 0 < k) (d0 : 0 ≤ d) (Q00 : 0 < Q0) (dc : ∀ t, 0 ≤ t → HasDerivAt c (ρ * (1 - c t) * Q t) t) (hQ : ∀ t, 0 ≤ t → Q0 ≤ Q t) (c0 : c 0 = 0)
    (dx : ∀ t, 0 ≤ t → HasDerivAt x (2 * along a lam k (c t) (x t)) t) (x0 : x 0 = 0) (dE : ∀ t, 0 ≤ t → HasDerivAt E (E' t) t) (rises : ∀ t, 0 ≤ t → 4 * along a lam k (c t) (x t) ^ 2 ≤ E' t) (E0 : -d ≤ E 0)
    {t : ℝ} (late : until_pays ρ a lam k d Q0 ≤ t) : 0 ≤ E t := by
  have lam0 : 0 < lam := a0.trans_lt pays
  set μ := lam - a with hμ
  have μ0 : 0 < μ := by rw [hμ]; linarith
  set T := Real.log (2 * lam / μ) / (2 * ρ * Q0) with hT
  have T0 : 0 ≤ T := div_nonneg (Real.log_nonneg (by rw [one_le_div μ0]; rw [hμ]; linarith)) (by positivity)
  have more : 0 ≤ 2 * μ * d / k ^ 2 := by positivity
  have S0 : 0 ≤ Real.log (1 + 2 * μ * d / k ^ 2) / (2 * μ) := div_nonneg (Real.log_nonneg (by linarith)) (by positivity)
  have late' : T + Real.log (1 + 2 * μ * d / k ^ 2) / (2 * μ) ≤ t := late
  have known : ∀ s, 0 ≤ s → (1 - c (T + s)) ^ 2 * lam ≤ μ / 2 := fun s hs => by
    have h := lacks ρ0.le dc hQ c0 (show 0 ≤ T + s by linarith)
    have e : 2 * ρ * Q0 * T = Real.log (2 * lam / μ) := by rw [hT]; field_simp
    have h' : Real.exp (-(2 * ρ * Q0 * (T + s))) ≤ μ / (2 * lam) := by
      have p : 0 ≤ 2 * ρ * Q0 * s := by positivity
      calc _ ≤ Real.exp (-Real.log (2 * lam / μ)) := Real.exp_le_exp.2 (by rw [mul_add, e]; linarith)
        _ = μ / (2 * lam) := by rw [Real.exp_neg, Real.exp_log (by positivity), inv_div]
    calc (1 - c (T + s)) ^ 2 * lam ≤ μ / (2 * lam) * lam := mul_le_mul_of_nonneg_right (h.trans h') lam0.le
      _ = μ / 2 := by field_simp
  have N : ∀ s, 0 ≤ s → 0 ≤ along a lam k (c (T + s)) (x (T + s)) ∧ 0 ≤ x (T + s) := fun s hs => never_against ρ0.le lam0 a0 k0 dc Q00.le hQ c0 dx x0 (by linarith)
  -- from there on the pull grows
  have grown : ∀ s, 0 ≤ s → k / 2 * Real.exp (μ * s) ≤ along a lam k (c (T + s)) (x (T + s)) := fun s hs => by
    have h := OffTheEdge.stays (f := fun y => along a lam k (c (T + y)) (x (T + y)) * Real.exp (-(μ * y))) (m := k / 2) (fun y hy => ((along_deriv dc dx (show 0 ≤ T + y by linarith)).comp_const_add T y).mul (((hasDerivAt_id y).const_mul μ).neg.exp)) (by
        have h1 := known 0 le_rfl
        have h2 := (N 0 le_rfl).2
        have h3 : (1 - c (T + 0)) ^ 2 ≤ 1 / 2 := by
          refine le_of_mul_le_mul_right (h1.trans ?_) lam0
          rw [hμ]; linarith
        have e : along a lam k (c (T + 0)) (x (T + 0)) = (μ - (1 - c (T + 0)) ^ 2 * lam) * x (T + 0) + (1 - (1 - c (T + 0)) ^ 2) * k := by unfold along; rw [hμ]; ring
        simp only [mul_zero, neg_zero, Real.exp_zero, mul_one]
        rw [e]
        have h4 := mul_nonneg (show 0 ≤ μ - (1 - c (T + 0)) ^ 2 * lam by linarith) h2
        have h5 := mul_le_mul_of_nonneg_right (show 1 / 2 ≤ 1 - (1 - c (T + 0)) ^ 2 by linarith) k0.le
        linarith) (fun y hy _ => by
      have ⟨v0, xx⟩ := N y hy
      have g : 0 ≤ Q (T + y) := Q00.le.trans (hQ _ (by linarith))
      have e1 : 0 ≤ 2 * ρ * (1 - c (T + y)) ^ 2 * Q (T + y) * (lam * x (T + y) + k) := by positivity
      have e2 := mul_nonneg (show 0 ≤ μ - 2 * ((1 - c (T + y)) ^ 2 * lam) by linarith [known y hy]) v0
      have e3 := mul_nonneg (show 0 ≤ 2 * ρ * (1 - c (T + y)) ^ 2 * Q (T + y) * (lam * x (T + y) + k) + (μ - 2 * ((1 - c (T + y)) ^ 2 * lam)) * along a lam k (c (T + y)) (x (T + y)) by linarith) (Real.exp_pos (-(μ * y))).le
      simp only [Pi.neg_apply, id_eq, mul_one]
      rw [hμ] at e3 ⊢
      linarith) hs
    have := mul_le_mul_of_nonneg_right h (Real.exp_pos (μ * s)).le
    rwa [mul_assoc (along a lam k (c (T + s)) (x (T + s))), ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one] at this
  have start : -d ≤ E T := OffTheEdge.stays dE E0 (fun s hs _ => (by positivity : (0 : ℝ) ≤ _).trans (rises s hs)) T0
  set s := t - T with hs
  have s0 : Real.log (1 + 2 * μ * d / k ^ 2) / (2 * μ) ≤ s := by rw [hs]; linarith
  have h := OffTheEdge.stays (f := fun y => E (T + y) - k ^ 2 / (2 * μ) * Real.exp (2 * μ * y)) (m := -d - k ^ 2 / (2 * μ)) (fun y hy => ((dE (T + y) (by linarith)).comp_const_add T y).sub ((((hasDerivAt_id y).const_mul (2 * μ)).exp).const_mul (k ^ 2 / (2 * μ)))) (by simpa using start) (fun y hy _ => by
    have g := rises (T + y) (by linarith)
    have sq := mul_self_le_mul_self (by positivity) (grown y hy)
    have e : k / 2 * Real.exp (μ * y) * (k / 2 * Real.exp (μ * y)) = k ^ 2 / 4 * Real.exp (2 * μ * y) := by
      rw [show 2 * μ * y = μ * y + μ * y by ring, Real.exp_add]; ring
    have e' : k ^ 2 / (2 * μ) * (Real.exp (2 * μ * id y) * (2 * μ * 1)) = k ^ 2 * Real.exp (2 * μ * y) := by simp only [id_eq]; field_simp
    rw [e']
    rw [e] at sq
    linarith) (S0.trans s0)
  have big : 1 + 2 * μ * d / k ^ 2 ≤ Real.exp (2 * μ * s) := by
    rw [div_le_iff₀ (by positivity)] at s0
    rw [← Real.log_le_iff_le_exp (by positivity)]; linarith
  have m := mul_le_mul_of_nonneg_left big (show 0 ≤ k ^ 2 / (2 * μ) by positivity)
  have e : k ^ 2 / (2 * μ) * (1 + 2 * μ * d / k ^ 2) = k ^ 2 / (2 * μ) + d := by field_simp
  have e2 : T + s = t := by rw [hs]; ring
  rw [e] at m
  simp only [e2] at h
  linarith

/-- **So this is the most that is lost first.** -/
theorem floor (r0 : 0 ≤ r) (ρ0 : 0 < ρ) (a0 : 0 ≤ a) (good : a < lam) (k0 : 0 < k) (d0 : 0 ≤ d) (Q00 : 0 < Q0) (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * E t) t) (dc : ∀ t, 0 ≤ t → HasDerivAt c (ρ * (1 - c t) * Q t) t) (hQ : ∀ t, 0 ≤ t → Q0 ≤ Q t) (c0 : c 0 = 0)
    (dx : ∀ t, 0 ≤ t → HasDerivAt x (2 * along a lam k (c t) (x t)) t) (x0 : x 0 = 0) (dE : ∀ t, 0 ≤ t → HasDerivAt E (E' t) t) (rises : ∀ t, 0 ≤ t → 4 * along a lam k (c t) (x t) ^ 2 ≤ E' t) (E0 : -d ≤ E 0)
    {t : ℝ} (t0 : 0 ≤ t) : l 0 - r * d * until_pays ρ a lam k d Q0 ≤ l t := by
  have low : ∀ s, 0 ≤ s → -d ≤ E s := fun s hs => OffTheEdge.stays dE E0 (fun y hy _ => (by positivity : (0 : ℝ) ≤ _).trans (rises y hy)) hs
  have slow : ∀ s, 0 ≤ s → l 0 ≤ l s + r * d * s := fun s hs => OffTheEdge.stays (f := fun y => l y + r * d * y) (fun y hy => (dl y hy).add ((hasDerivAt_id y).const_mul (r * d))) (by simp) (fun y hy _ => by
    have := mul_le_mul_of_nonneg_left (low y hy) r0
    linarith) hs
  have U0 : 0 ≤ until_pays ρ a lam k d Q0 := by
    have : 0 < lam - a := by linarith
    have h1 : 0 ≤ Real.log (2 * lam / (lam - a)) := Real.log_nonneg (by rw [one_le_div this]; linarith)
    have more : 0 ≤ 2 * (lam - a) * d / k ^ 2 := by positivity
    have h2 : 0 ≤ Real.log (1 + 2 * (lam - a) * d / k ^ 2) := Real.log_nonneg (by linarith)
    unfold until_pays; positivity
  have most : 0 ≤ r * d * until_pays ρ a lam k d Q0 := by positivity
  refine OffTheEdge.stays dl (by linarith) (fun s hs h => mul_nonneg r0 ?_) t0
  by_contra! neg
  have early : s < until_pays ρ a lam k d Q0 := by
    by_contra! late
    exact absurd (pays ρ0 a0 good k0 d0 Q00 dc hQ c0 dx x0 dE rises E0 late) (not_le.2 neg)
  have := mul_le_mul_of_nonneg_left early.le (mul_nonneg r0 d0)
  linarith [slow s hs]

end sum

variable {S T J : Type*} [Fintype S] [Fintype T] [Fintype J] {a r ρ : ℝ} {G : Matrix S T ℝ} {l c : ℝ → ℝ} {w : J → ℝ → T → ℝ}

/-- What the news is worth to a use `c`. -/
def used (c : ℝ) : ℝ := 1 - (1 - c) ^ 2

/-- What is shown in all, at size one. -/
def shown (G : Matrix S T ℝ) (w : J → T → ℝ) : ℝ := ∑ j, (G *ᵥ w j) ⬝ᵥ (G *ᵥ w j)

/-- **From fresh draws and no use at all.** Time is counted in what the size `e^l` has summed to; use, leans and size all follow the slope of the return. -/
theorem takes_hold [DecidableEq T] (r0 : 0 ≤ r) (ρ0 : 0 < ρ) (a0 : 0 ≤ a) {free : J → Finset T}
    (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * ∑ j, worth a (used (c t)) G (w j t)) t) (dc : ∀ t, 0 ≤ t → HasDerivAt c (ρ * (1 - c t) * shown G fun j => w j t) t) (c0 : c 0 = 0)
    (dw : ∀ j t, 0 ≤ t → ∀ i, HasDerivAt (fun s => w j s i) (if i ∈ free j then 2 * pull a (used (c t)) G (w j t) i else 0) t)
    {z : J} (last : ∀ i ∈ free z, ∀ s, G s i = 0) (seen : 0 < (G *ᵥ w z 0) ⬝ᵥ (G *ᵥ w z 0))
    (k : J) {q : T → ℝ} {lam : ℝ} (one : q ⬝ᵥ q = 1) (only : ∀ i ∉ free k, q i = 0) (way : ∀ i ∈ free k, (Gᵀ *ᵥ (G *ᵥ q)) i = lam * q i) (good : a < lam)
    (no_lean : q ⬝ᵥ w k 0 = 0) (told : 0 < (G *ᵥ q) ⬝ᵥ (G *ᵥ w k 0)) :
    let d := a * ∑ j, w j 0 ⬝ᵥ w j 0
    let U := until_pays ρ a lam ((G *ᵥ q) ⬝ᵥ (G *ᵥ w k 0)) d ((G *ᵥ w z 0) ⬝ᵥ (G *ᵥ w z 0))
    (∀ t, 0 ≤ t → l 0 - r * d * U ≤ l t) ∧ ∀ t, U ≤ t → 0 ≤ ∑ j, worth a (used (c t)) G (w j t) := by
  intro d U
  have restrict : ∀ f : T → ℝ, q ⬝ᵥ f = ∑ i ∈ free k, q i * f i := fun f => (sum_subset (subset_univ _) fun i _ h => by rw [only i h, zero_mul]).symm
  have dwk : ∀ t, 0 ≤ t → HasDerivAt (fun s => q ⬝ᵥ w k s) (2 * (q ⬝ᵥ pull a (used (c t)) G (w k t))) t := fun t t0 => by
    have h := dot_deriv q (dw k t t0)
    convert h using 1
    rw [restrict, restrict, mul_sum]
    exact sum_congr rfl fun i hi => by rw [ite_eq_left hi]; ring
  -- what is seen of the course: what leans on it, and what the draw itself does
  have dG : ∀ t, 0 ≤ t → HasDerivAt (fun s => (Gᵀ *ᵥ (G *ᵥ q)) ⬝ᵥ w k s) (lam * (2 * (q ⬝ᵥ pull a (used (c t)) G (w k t)))) t := fun t t0 => by
    have h := dot_deriv (Gᵀ *ᵥ (G *ᵥ q)) (dw k t t0)
    convert h using 1
    simp only [dotProduct, mul_ite, mul_zero, sum_ite_mem, univ_inter]
    have := restrict (pull a (used (c t)) G (w k t))
    simp only [dotProduct] at this
    rw [this, mul_sum, mul_sum]
    exact sum_congr rfl fun i hi => by rw [way i hi]; ring
  have swap : ∀ v : T → ℝ, (Gᵀ *ᵥ (G *ᵥ q)) ⬝ᵥ v = (G *ᵥ q) ⬝ᵥ (G *ᵥ v) := fun v => by rw [mulVec_transpose, ← dotProduct_mulVec]
  have parts : ∀ t, 0 ≤ t → (G *ᵥ q) ⬝ᵥ (G *ᵥ w k t) = lam * (q ⬝ᵥ w k t) + (G *ᵥ q) ⬝ᵥ (G *ᵥ w k 0) := fun t t0 => by
    have h : ∀ s, 0 ≤ s → HasDerivAt (fun s => (Gᵀ *ᵥ (G *ᵥ q)) ⬝ᵥ w k s - lam * (q ⬝ᵥ w k s)) 0 s := fun s hs => by
      convert (dG s hs).sub ((dwk s hs).const_mul lam) using 1; ring
    have h1 := OffTheEdge.stays h le_rfl (fun _ _ _ => le_rfl) t0
    have h2 := OffTheEdge.stays (fun s hs => (h s hs).neg) le_rfl (fun _ _ _ => by simp) t0
    simp only [Pi.neg_apply, swap, no_lean] at h1 h2
    linarith
  have al : ∀ t, 0 ≤ t → q ⬝ᵥ pull a (used (c t)) G (w k t) = along a lam ((G *ᵥ q) ⬝ᵥ (G *ᵥ w k 0)) (c t) (q ⬝ᵥ w k t) := fun t t0 => by
    rw [pull_dot, parts t t0]; rfl
  have hold : ∀ t, 0 ≤ t → G *ᵥ w z t = G *ᵥ w z 0 := fun t t0 => by
    funext i
    have h : ∀ s, 0 ≤ s → HasDerivAt (fun s => (G *ᵥ w z s) i) 0 s := fun s hs => by
      have h := dot_deriv (G i) (dw z s hs)
      have e : G i ⬝ᵥ (fun j => if j ∈ free z then 2 * pull a (used (c s)) G (w z s) j else 0) = 0 := by
        rw [dotProduct]
        refine sum_eq_zero fun j _ => ?_
        by_cases hj : j ∈ free z
        · rw [last j hj i, zero_mul]
        · rw [ite_eq_right hj, mul_zero]
      rw [e] at h
      exact h
    have h1 := OffTheEdge.stays h le_rfl (fun _ _ _ => le_rfl) t0
    have h2 := OffTheEdge.stays (fun s hs => (h s hs).neg) le_rfl (fun _ _ _ => by simp) t0
    simp only [Pi.neg_apply] at h2
    linarith
  have hQ : ∀ t, 0 ≤ t → (G *ᵥ w z 0) ⬝ᵥ (G *ᵥ w z 0) ≤ shown G fun j => w j t := fun t t0 => by
    have := single_le_sum (f := fun j => (G *ᵥ w j t) ⬝ᵥ (G *ᵥ w j t)) (fun j _ => sum_nonneg fun i _ => mul_self_nonneg _) (mem_univ z)
    simp only [hold t t0] at this
    exact this
  have dE : ∀ t, 0 ≤ t → HasDerivAt (fun s => ∑ j, worth a (used (c s)) G (w j s)) (2 * ρ * (1 - c t) ^ 2 * (shown G fun j => w j t) * (shown G fun j => w j t) + ∑ j, 4 * ∑ i ∈ free j, pull a (used (c t)) G (w j t) i ^ 2) t := fun t t0 => by
    have db : HasDerivAt (fun s => used (c s)) (2 * ρ * (1 - c t) ^ 2 * shown G fun j => w j t) t := by
      convert (((dc t t0).const_sub 1).pow 2).const_sub 1 using 1
      · rfl
      · norm_num; ring
    have each : ∀ j, HasDerivAt (fun s => worth a (used (c s)) G (w j s)) ((2 * ρ * (1 - c t) ^ 2 * shown G fun j => w j t) * ((G *ᵥ w j t) ⬝ᵥ (G *ᵥ w j t)) + 4 * ∑ i ∈ free j, pull a (used (c t)) G (w j t) i ^ 2) t := fun j => by
      set f : T → ℝ := fun i => if i ∈ free j then 2 * pull a (used (c t)) G (w j t) i else 0 with hf
      have dGw : ∀ i, HasDerivAt (fun s => (G *ᵥ w j s) i) ((G *ᵥ f) i) t := fun i => dot_deriv (G i) (dw j t t0)
      have h := (db.mul (square_deriv (w := fun s => G *ᵥ w j s) dGw)).sub ((square_deriv (dw j t t0)).const_mul a)
      convert h using 1
      · rfl
      · have e : 4 * ∑ i ∈ free j, pull a (used (c t)) G (w j t) i ^ 2 = 2 * (f ⬝ᵥ pull a (used (c t)) G (w j t)) := by
          simp only [hf, dotProduct, ite_mul, zero_mul, sum_ite_mem, univ_inter]
          rw [mul_sum, mul_sum]
          exact sum_congr rfl fun i _ => by ring
        rw [e, pull_dot, dotProduct_comm (G *ᵥ f), dotProduct_comm f]; ring
    convert HasDerivAt.fun_sum fun j (_ : j ∈ univ) => each j using 1
    rw [sum_add_distrib]
    exact congrArg₂ _ (mul_sum univ (fun j => (G *ᵥ w j t) ⬝ᵥ (G *ᵥ w j t)) _) rfl
  have rises : ∀ t, 0 ≤ t → 4 * along a lam ((G *ᵥ q) ⬝ᵥ (G *ᵥ w k 0)) (c t) (q ⬝ᵥ w k t) ^ 2 ≤ 2 * ρ * (1 - c t) ^ 2 * (shown G fun j => w j t) * (shown G fun j => w j t) + ∑ j, 4 * ∑ i ∈ free j, pull a (used (c t)) G (w j t) i ^ 2 := fun t t0 => by
    rw [← al t t0]
    have cs := sum_mul_sq_le_sq_mul_sq (free k) q (pull a (used (c t)) G (w k t))
    have n : ∑ i ∈ free k, q i ^ 2 = 1 := by rw [← one, restrict]; exact sum_congr rfl fun i _ => sq _
    rw [n, one_mul, ← restrict] at cs
    have s := single_le_sum (f := fun j => 4 * ∑ i ∈ free j, pull a (used (c t)) G (w j t) i ^ 2) (fun j _ => mul_nonneg (by norm_num) (sum_nonneg fun i _ => sq_nonneg _)) (mem_univ k)
    have g : 0 ≤ 2 * ρ * (1 - c t) ^ 2 * (shown G fun j => w j t) * (shown G fun j => w j t) := by
      rw [mul_assoc]; exact mul_nonneg (by positivity) (mul_self_nonneg _)
    linarith
  have E0 : -d ≤ ∑ j, worth a (used (c 0)) G (w j 0) := by
    simp only [worth, used, c0, d]
    rw [mul_sum, ← sum_neg_distrib]
    exact sum_le_sum fun j _ => by norm_num
  have d0 : 0 ≤ d := mul_nonneg a0 (sum_nonneg fun j _ => sum_nonneg fun i _ => mul_self_nonneg _)
  have dx : ∀ t, 0 ≤ t → HasDerivAt (fun s => q ⬝ᵥ w k s) (2 * along a lam ((G *ᵥ q) ⬝ᵥ (G *ᵥ w k 0)) (c t) (q ⬝ᵥ w k t)) t := fun t t0 => by
    rw [← al t t0]; exact dwk t t0
  exact ⟨fun t t0 => floor (Q := fun t => shown G fun j => w j t) r0 ρ0 a0 good told d0 seen dl dc hQ c0 dx no_lean dE rises E0 t0,
    fun t late => pays (Q := fun t => shown G fun j => w j t) ρ0 a0 good told d0 seen dc hQ c0 dx no_lean dE rises E0 late⟩

end UseFromNone
end Bamdp
#print axioms Bamdp.UseFromNone.lacks
#print axioms Bamdp.UseFromNone.never_against
#print axioms Bamdp.UseFromNone.pays
#print axioms Bamdp.UseFromNone.floor
#print axioms Bamdp.UseFromNone.takes_hold
