import BamdpFullBelief
import BamdpLinearFloor

/-!
# Axes not shared: strays by the filter's own root

The body of `BamdpLinearFloor` where its numbers are all worked out: known moves, `R = 0`, `B` with an inverse, any `A`, any `Q > 0`, any number of directions, any finitely many kicks alike in chance with mean 0. An act is then the place it means (`free_means`) and lacks `(a - E v) · Q (a - E v) / 2`, `E = Q⁻¹` (`free_lacks`, against `Moves.lacks_any`). `v` is hidden, no part of it told. One unbroken life, pay with normal chance `Y`, a normal prior round nought, the exact filter over whole places.

**In short.** An agent that goes to `E (g + F ε)`, `g` its mean, `F` any root of the filter's spread, `ε` a sign by lot for each column, loses in the mean over the prior: a log where every direction is kicked, `N^(1/4)` where one is not, `3 Y √N` a direction at most, each times a factor of the prior here (`1 + θ` and a log beside in `fair_dark`, see 2). It isn't told what is kicked, nor `N`. The kicks and the best place's own telling needn't be counted ahead: the price is `T / 2` of what is left unknown, with **`T` the acts done, not the acts left**.

**1. The agents**
* `coin`: as above. `F` is kept by `pot`, some `d²` sums an act and nothing solved (`pot_step`: it is the filter's step). A stray costs in the mean just what the mean has wrong by itself (`coin_cost`).
* `score`: what a place falls short of the mean's own best, and `T / 2 · tr (E C)` after the write there. `Fair`: no worse by it than the coins, at every record. `best`: the best of the coins' `2^d` places and any others one may list, certainty among them, with no lots.

**2. The upper side**
* `fair_loses`: any `Fair` agent loses in the mean over the prior at most the mean of `Σ due T w`,

      due T w = 4 Y² rough(w)² · tr (E (T (E w)(E w)ᵀ + T W + √(8 T) Y E)⁻¹).

  In each world what its own best place tells, what the kicks tell, and strays worth `Y √T` in all. That the mean isn't known beforehand does no harm: the dues are a function of the world, so their mean under the belief stays put whatever is done (`stays`), and one act's gain is set against them world by world (`row_int`).
* `fair_apart`: `4 Y² (1 + log N) Σ E j j / c j` over the kicked and `3 Y √N Σ E j j / l j` over the others. How many are kicked isn't in the second sum. Along axes where `Q = 1` and `W` is diagonal each open direction counts as 1.
* `fair_root`: `3 Y d √N` in every body here. No condition of `Q` in it.
* `fair_lone`, `fair_quarter`: all but one direction kicked, or no others: `N^(1/4)`, as `Y^(3/2) N^(1/4)`.
* `fair_log`: `W > 0`.

  Read again in `review/untilwrong/UntilWrongAny.lean`, and made better: `rough²` goes, for `1 + θ` and a log beside (`fair_tight`, `fair_dark`), and the floors hold in the same body for any agent on any record, so with `m ≥ 2` directions the kicks tell nothing of a `Fair` agent is within `6 (1 + θ) m / (m - 1)` and a log of any other (`beside_any`).

  These meet in `N` the floors of the other files: `free_root` (dead planes, `m Y √(N / 512)`), `free_quarter` (one dead direction, `Y^(3/2) N^(1/4)`; `review/untilwrong/UntilWrongLinearFloor.lean`). Not to the letter in one body: there the pay is seen as `± G`, here with normal chance.

**Drawn** (jobs 47942 to 47944, the dues 47946 to 47948; one error in brackets; loss at `1e4 / 1e5 / 1e6` acts, prior 1).

`d = 2`, `Q = [[1, 1/2], [1/2, 3/2]]`, kicks `± 1` along the first axis, `Y = 1`; 96 worlds, 48 lives for each of the two others:

      agent                      prior                  v = Q (1, 1)       v = Q (1, 0)
      nothing done               8800 / 88000 / 880000  17500 / .. / 1.75e6  5000 / .. / 5e5
      certainty                  720 / 4800 / 17000     416 / 789 / 794    33 / 101 / 324
      coin                       48 / 84 / 142 (21)     33 / 41 / 51       110 / 361 / 1111
      best, coins and certainty  41 / 72 / 116 (22)     27 / 30 / 34       93 / 276 / 865
      top by lot                 48 / 85 / 135 (17)     36 / 43 / 52       103 / 304 / 985
      best, top and certainty    39 / 69 / 129 (39)     24 / 28 / 33       93 / 275 / 847

`N^(1/4)` is a factor 1.8 for each ten. `best` does as well as the plan with the mean's place counted ahead (35 / 65 / 125 in `BamdpFullBelief`, other draws). At `v = Q (1, 0)` the best place tells nothing of the second axis: `√N`, and certainty is luckier there. "top": strays along the one top direction of what is unknown and matters; nothing is proved of it.

`d = 4`, `Q` with 2 on and `± 1/2` off the diagonal, kicks along two axes, `Y = 1`, 48 worlds: certainty 1740 / 11400 / 72600, coin 151 / 413 / 1200 (57), best 137 / 387 / 1130 (79), top 147 / 397 / 1140 (60), nothing done 9.7e5 at the end.

What `fair_loses` says for the first body: 51000 / 85000 / 137000 at `Y = 1`, 3900 / 7300 / 13200 at `Y = 4` (coin there 316 / 621 / 1111, nothing done 8800 / 88000 / 880000). Most of what is too much is `rough²`: with `rough = 1` it would be 122 / 236 / 446 and 841 / 1710 / 3350.

## Limits
* `R = 0`, `B` with an inverse. For other bodies nothing is shown, and it stalls (by hand): the best place then hangs on where one is, kicks carried over may cancel in it what the mean's place would tell, and only kicks and strays could be counted.
* In the mean over the prior. At one world with a place that tells of all, the dues are a log, but that this world's loss is within its own dues isn't shown.
* `rough(w) = 1 + 3 (d · E w · S E w + β) / Y²`, `S` the prior's spread, `β` the longest kick by `S`: from bounding the chance in the pay by its size at the start, at every act. Drawn it isn't there. With it the **closed forms** (`much`, `blur`) are for the order in `N` only: on the first body they are above doing nothing at `1e6` acts.
* With one direction not kicked, or none, the order in `N` is right in every body here, but the factor beside any agent hangs on the body and the prior. With two or more it doesn't (`beside_any`).
* Told: `Q`, `Y`, the prior's spread, and the moves. `best` is told how the kicks fall too, `coin` isn't.
* `fair_quarter` is for one direction not kicked. For more, only `√N` from above.
* Nothing on moves that aren't known.

New against the older files: acts done in place of acts left, dues world by world, strays by a root of `C`, and bounds with no axes shared. From memory, not looked up: Potter's root of the filter (1963); strays that fall as `T^(-1/2)` in known-order control (Simchowitz and Foster 2020) and posterior draws in linear bandits, which `coin` is near to with signs for normal draws. I don't know of `N^(1/4)` for such an agent and didn't search.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace FullBeliefAny
open NearBestMoves OnePrice LinearBody FullBelief Gaussian

/-! ### Forms -/

section Forms
variable {k : Type*} [Fintype k] [DecidableEq k] {C K A : Matrix k k ℝ}

/-- What a form may be worth at most, each `x` by itself. -/
lemma upto (hK : K.PosDef) (e x : k → ℝ) : 2 * (e ⬝ᵥ x) - x ⬝ᵥ K *ᵥ x ≤ e ⬝ᵥ K⁻¹ *ᵥ e := by
  have h1 := form_nonneg hK (x - K⁻¹ *ᵥ e)
  have h2 := (undo hK e).2
  have h3 := symm_form hK x (K⁻¹ *ᵥ e)
  rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, h2, h3, h2] at h1
  rw [dotProduct_comm x e, dotProduct_comm (K⁻¹ *ᵥ e) e] at h1
  linarith

lemma upto_mul (hK : K.PosDef) (e x : k → ℝ) {s : ℝ} (hs : 0 < s) : 2 * (e ⬝ᵥ x) - s * (x ⬝ᵥ K *ᵥ x) ≤ s⁻¹ * (e ⬝ᵥ K⁻¹ *ᵥ e) := by
  have h := upto hK e (s • x)
  rw [dotProduct_smul, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, smul_eq_mul] at h
  rw [inv_mul_eq_div, le_div_iff₀ hs]; nlinarith

/-- Products with a root, row by row. -/
lemma tr_form (G C : Matrix k k ℝ) : (Gᵀ * G * C).trace = ∑ i, G i ⬝ᵥ C *ᵥ G i := by
  rw [Matrix.mul_assoc, trace_mul_comm, trace]
  refine sum_congr rfl fun i _ => ?_
  rw [diag_apply, Matrix.mul_assoc, Matrix.mul_apply]
  rfl

lemma root_form (G : Matrix k k ℝ) (x : k → ℝ) : x ⬝ᵥ (Gᵀ * G) *ᵥ x = ∑ i, (G i ⬝ᵥ x) ^ 2 := by
  rw [← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
  exact sum_congr rfl fun i _ => by rw [sq]; rfl

/-- The filter's step, as a form. -/
lemma step_eq {v : ℝ} (hC : C.PosDef) (z x : k → ℝ) : x ⬝ᵥ Belief.stepP v z C *ᵥ x = x ⬝ᵥ C *ᵥ x - (z ⬝ᵥ C *ᵥ x) ^ 2 / (v + z ⬝ᵥ C *ᵥ z) := by
  rw [Account.step_form hC, div_eq_inv_mul]

/-- **The step of the root of what isn't known** (Potter), with no matrix solved. -/
noncomputable def pot (v : ℝ) (z : k → ℝ) (F : Matrix k k ℝ) : Matrix k k ℝ :=
  F - ((v + Fᵀ *ᵥ z ⬝ᵥ Fᵀ *ᵥ z) + √(v * (v + Fᵀ *ᵥ z ⬝ᵥ Fᵀ *ᵥ z)))⁻¹ • vecMulVec (F *ᵥ (Fᵀ *ᵥ z)) (Fᵀ *ᵥ z)

lemma pot_step {v : ℝ} (hv : 0 < v) (z : k → ℝ) (F : Matrix k k ℝ) : pot v z F * (pot v z F)ᵀ = Belief.stepP v z (F * Fᵀ) := by
  set f := Fᵀ *ᵥ z with hf
  have h0 : 0 ≤ f ⬝ᵥ f := by simpa using dotProduct_star_self_nonneg f
  set s := v + f ⬝ᵥ f with hs
  have s0 : 0 < s := by linarith
  set r := √(v * s) with hr
  have r2 : r ^ 2 = v * s := Real.sq_sqrt (by positivity)
  have r0 : 0 ≤ r := Real.sqrt_nonneg _
  set γ := (s + r)⁻¹ with hγ
  have g1 : 2 * γ - γ ^ 2 * (f ⬝ᵥ f) = s⁻¹ := by
    have : f ⬝ᵥ f = s - v := by rw [hs]; ring
    rw [this, hγ]; have : s + r ≠ 0 := by positivity
    field_simp; nlinarith
  have e1 : z ⬝ᵥ (F * Fᵀ) *ᵥ z = f ⬝ᵥ f := by rw [← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]
  have e2 : (F * Fᵀ) *ᵥ z = F *ᵥ f := by rw [← mulVec_mulVec]
  have e3 : pot v z F = F - γ • vecMulVec (F *ᵥ f) f := rfl
  have e4 : F * vecMulVec f (F *ᵥ f) = vecMulVec (F *ᵥ f) (F *ᵥ f) := by rw [mul_vecMulVec]
  have e5 : vecMulVec (F *ᵥ f) f * Fᵀ = vecMulVec (F *ᵥ f) (F *ᵥ f) := by rw [vecMulVec_mul, vecMul_transpose]
  have e6 : vecMulVec (F *ᵥ f) z * (F * Fᵀ) = vecMulVec (F *ᵥ f) (F *ᵥ f) := by rw [vecMulVec_mul, ← vecMul_vecMul, ← mulVec_transpose F z, ← hf, vecMul_transpose]
  have L : Belief.stepP v z (F * Fᵀ) = F * Fᵀ - s⁻¹ • vecMulVec (F *ᵥ f) (F *ᵥ f) := by
    have e0 : vecMulVec (Belief.gain v (F * Fᵀ) z) (0 : k → ℝ) = 0 := by ext; simp [vecMulVec_apply]
    rw [Belief.stepP, Belief.kda, e0, add_zero, Matrix.sub_mul, Matrix.one_mul, Belief.gain, Belief.spread, e1, e2, smul_vecMulVec, Matrix.smul_mul, e6]
  rw [L, e3, transpose_sub, transpose_smul, transpose_vecMulVec, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.mul_smul, Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, e4, e5, vecMulVec_mul_vecMulVec, ← g1, vecMulVec_smul, smul_smul, sub_smul, smul_smul]
  have : γ * γ * (f ⬝ᵥ f) = γ ^ 2 * (f ⬝ᵥ f) := by ring
  rw [two_mul, add_smul]
  rw [this]
  abel
end Forms

/-! ### The body and the life on it -/

variable {k O L : Type*} [Fintype k] [DecidableEq k] [Fintype O] [Nonempty O] [Fintype L] [Nonempty L]

/-- Known moves of any kind whose acts are free and reach everywhere (`free_lacks`): an act is the place it means, and comes down kicked. It is paid `z · v - z · Q z / 2` for the place `z` it comes to, seen with a normal chance `Y`; `v` is hidden. The kicks are any finitely many, alike in chance, with mean 0. No axes are shared. -/
structure Body (k O : Type*) [Fintype k] [DecidableEq k] [Fintype O] where
  Q : Matrix k k ℝ
  hQ : Q.PosDef
  κ : O → k → ℝ
  even : ∑ o, κ o = 0
  Y : ℝ
  hY : 0 < Y

/-- What an agent keeps: its mean, and a root of what it doesn't know. -/
abbrev St (k : Type*) [Fintype k] [DecidableEq k] := (k → ℝ) × {F : Matrix k k ℝ // F.det ≠ 0}

/-- What it doesn't know: the spread of its belief. -/
def spr (h : St k) : Matrix k k ℝ := h.2.1 * h.2.1ᵀ

lemma spr_pos (h : St k) : (spr h).PosDef := by
  have h1 : IsUnit (h.2.1ᵀ).det := by rw [det_transpose]; exact h.2.2.isUnit
  have := Matrix.PosDef.conjTranspose_mul_mul_same (PosDef.one (n := k) (R := ℝ)) (B := h.2.1ᵀ) (mulVec_injective_of_isUnit ((isUnit_iff_isUnit_det _).2 h1))
  simpa [spr, conjTranspose_eq_transpose_of_trivial] using this

/-- What is believed, as a density over the worlds. -/
noncomputable def bel (h : St k) (w : k → ℝ) : ℝ≥0∞ := ENNReal.ofReal (Belief.normalVec (spr h) h.1 w)

lemma bel_one (h : St k) : ∫⁻ w, bel h w = 1 := by
  obtain ⟨h1, h2⟩ := Belief.normalVec_integral (spr_pos h) h.1
  simp only [bel]
  rw [← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normalVec_nonneg _ _ _), h2, ENNReal.ofReal_one]

lemma bel_meas (h : St k) : Measurable (bel h) := (normalVec_cont _ _).measurable.ennreal_ofReal

namespace Body
variable (D : Body k O)

/-- Where who is told `v` goes: `E v`. -/
noncomputable def E : Matrix k k ℝ := D.Q⁻¹

lemma E_pos : D.E.PosDef := D.hQ.inv
lemma v_pos : 0 < D.Y ^ 2 := by have := D.hY; positivity

lemma pot_det (h : St k) (z : k → ℝ) : (pot (D.Y ^ 2) z h.2.1).det ≠ 0 := by
  have h1 := (Belief.stepP_posDef (φ := z) D.v_pos (spr_pos h)).det_pos
  rw [spr, ← pot_step D.v_pos, det_mul, det_transpose] at h1
  exact fun h => by rw [h] at h1; simp at h1

/-- **The write** at the place `z` and the pay `y`: the filter over whole places, `d²` sums. -/
noncomputable def nx (h : St k) (z : k → ℝ) (y : ℝ) : St k :=
  (h.1 + (y - z ⬝ᵥ h.1) • Belief.gain (D.Y ^ 2) (spr h) z, ⟨pot (D.Y ^ 2) z h.2.1, D.pot_det h z⟩)

lemma nx_spr (h z y) : spr (D.nx h z y) = Belief.stepP (D.Y ^ 2) z (spr h) := pot_step D.v_pos z h.2.1

/-- What an act that means `a` falls short by beside who is told `w`. -/
noncomputable def short (w a : k → ℝ) : ℝ := (a - D.E *ᵥ w) ⬝ᵥ D.Q *ᵥ (a - D.E *ᵥ w) / 2

/-- One act: it comes down kicked, the pay is seen, `f` is what comes after. -/
noncomputable def go (f : (k → ℝ) → St k → ℝ≥0∞) (w : k → ℝ) (h : St k) (a : k → ℝ) : ℝ≥0∞ :=
  mid fun o => ∫⁻ y, nrm D.Y ((a + D.κ o) ⬝ᵥ w) y * f w (D.nx h (a + D.κ o) y)

/-- What an agent loses in the world `w` over `n` acts more, `t` being behind it. `σ t h l`: the place it means after `t` acts, at `h`, by the lots `l`. -/
noncomputable def lost (σ : ℕ → St k → L → k → ℝ) : ℕ → ℕ → (k → ℝ) → St k → ℝ≥0∞
  | 0, _, _, _ => 0
  | n + 1, t, w, h => mid fun l => ENNReal.ofReal (D.short w (σ t h l)) + D.go (lost σ n (t + 1)) w h (σ t h l)

/-! ### It can be told from the record -/

lemma spr_meas : Measurable (spr : St k → Matrix k k ℝ) := by
  have h1 : Measurable fun h : St k => h.2.1 := measurable_subtypeVal.comp measurable_snd
  refine meas_matrix fun i j => ?_
  simp only [spr, Matrix.mul_apply, transpose_apply]
  exact Finset.measurable_sum _ fun l _ => (meas_entry h1 i l).mul (meas_entry h1 j l)

lemma pot_meas {X : Type*} [MeasurableSpace X] {z : X → k → ℝ} {F : X → Matrix k k ℝ} (hz : Measurable z) (hF : Measurable F) (v : ℝ) : Measurable fun x => pot v (z x) (F x) := by
  have h1 : Measurable fun x => (F x)ᵀ *ᵥ z x := meas_mulVec (meas_matrix fun i j => meas_entry hF j i) hz
  have h2 : Measurable fun x => F x *ᵥ ((F x)ᵀ *ᵥ z x) := meas_mulVec hF h1
  have h3 : Measurable fun x => v + (F x)ᵀ *ᵥ z x ⬝ᵥ (F x)ᵀ *ᵥ z x := (meas_dot h1 h1).const_add v
  have h4 : Measurable fun x => (v + (F x)ᵀ *ᵥ z x ⬝ᵥ (F x)ᵀ *ᵥ z x + √(v * (v + (F x)ᵀ *ᵥ z x ⬝ᵥ (F x)ᵀ *ᵥ z x)))⁻¹ := (h3.add (h3.const_mul v).sqrt).inv
  refine meas_matrix fun i j => ?_
  simp only [pot, Matrix.sub_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
  exact (meas_entry hF i j).sub (h4.mul (((measurable_pi_apply i).comp h2).mul ((measurable_pi_apply j).comp h1)))

lemma nx_meas : Measurable fun p : St k × (k → ℝ) × ℝ => D.nx p.1 p.2.1 p.2.2 := by
  have hz : Measurable fun p : St k × (k → ℝ) × ℝ => p.2.1 := measurable_snd.fst
  have hg : Measurable fun p : St k × (k → ℝ) × ℝ => p.1.1 := measurable_fst.fst
  have hF : Measurable fun p : St k × (k → ℝ) × ℝ => p.1.2.1 := measurable_subtypeVal.comp measurable_fst.snd
  refine Measurable.prodMk ?_ (Measurable.subtype_mk (pot_meas hz hF _))
  refine Measurable.of_eval fun i => ?_
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  exact ((measurable_pi_apply i).comp hg).add ((measurable_snd.snd.sub (meas_dot hz hg)).mul (meas_gain (D.Y ^ 2) (spr_meas.comp measurable_fst) hz i))

variable {D} {f g : (k → ℝ) → St k → ℝ≥0∞} {σ : ℕ → St k → L → k → ℝ}

lemma go_meas (hf : Measurable fun p : (k → ℝ) × St k => f p.1 p.2) {s : St k → k → ℝ} (hs : Measurable s) : Measurable fun p : (k → ℝ) × St k => D.go f p.1 p.2 (s p.2) := by
  refine mid_meas fun o => ?_
  have hz : Measurable fun q : ((k → ℝ) × St k) × ℝ => s q.1.2 + D.κ o := (hs.comp measurable_fst.snd).add_const _
  refine Measurable.lintegral_prod_right' (f := fun q : ((k → ℝ) × St k) × ℝ => nrm D.Y ((s q.1.2 + D.κ o) ⬝ᵥ q.1.1) q.2 * f q.1.1 (D.nx q.1.2 (s q.1.2 + D.κ o) q.2)) ?_
  refine Measurable.mul (meas_normal (meas_dot hz measurable_fst.fst) measurable_const measurable_snd).ennreal_ofReal ?_
  exact hf.comp (measurable_fst.fst.prodMk (D.nx_meas.comp (measurable_fst.snd.prodMk (hz.prodMk measurable_snd))))

lemma short_meas {X : Type*} [MeasurableSpace X] {w a : X → k → ℝ} (hw : Measurable w) (ha : Measurable a) : Measurable fun x => ENNReal.ofReal (D.short (w x) (a x)) := by
  have h1 : Measurable fun x => a x - D.E *ᵥ w x := ha.sub (meas_mulVec measurable_const hw)
  exact ((meas_dot h1 (meas_mulVec measurable_const h1)).div_const 2).ennreal_ofReal

lemma lost_meas (hσ : ∀ t l, Measurable fun h => σ t h l) (n) : ∀ t, Measurable fun p : (k → ℝ) × St k => D.lost σ n t p.1 p.2 := by
  induction n with
  | zero => exact fun _ => measurable_const
  | succ n ih =>
    intro t
    simp only [lost]
    refine mid_meas fun l => ?_
    have h1 : Measurable fun p : (k → ℝ) × St k => ENNReal.ofReal (D.short p.1 (σ t p.2 l)) := short_meas measurable_fst ((hσ t l).comp measurable_snd)
    exact h1.add (go_meas (f := D.lost σ n (t + 1)) (s := fun h => σ t h l) (ih (t + 1)) (hσ t l))

lemma nrm_meas (Y c : ℝ) : Measurable (nrm Y c) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
lemma nx_along (h : St k) (z : k → ℝ) : Measurable fun y => D.nx h z y := by
  refine Measurable.prodMk (Measurable.of_eval fun i => ?_) measurable_const
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  exact ((measurable_id.sub_const _).mul_const _).const_add _

/-- **The filter is what is believed**, whatever the acts were chosen by. -/
lemma bayes (hf : Measurable fun p : (k → ℝ) × St k => f p.1 p.2) (h z) :
    ∫⁻ w, bel h w * ∫⁻ y, nrm D.Y (z ⬝ᵥ w) y * f w (D.nx h z y) = ∫⁻ y, ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ∫⁻ w, bel (D.nx h z y) w * f w (D.nx h z y) := by
  have key : ∀ w y, bel h w * nrm D.Y (z ⬝ᵥ w) y = ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * bel (D.nx h z y) w := fun w y => by
    simp only [bel, nrm, D.nx_spr]
    rw [← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), ← ENNReal.ofReal_mul (normal_nonneg _ _ _), Belief.normal_step D.v_pos (spr_pos h)]
    rfl
  have m1 : Measurable fun q : (k → ℝ) × ℝ => nrm D.Y (z ⬝ᵥ q.1) q.2 := (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal
  have m2 : Measurable fun q : (k → ℝ) × ℝ => f q.1 (D.nx h z q.2) := hf.comp (measurable_fst.prodMk ((nx_along h z).comp measurable_snd))
  have m3 : ∀ h, Measurable fun w => f w h := fun h => hf.comp (measurable_id.prodMk measurable_const)
  have m4 : ∀ w, Measurable fun y => f w (D.nx h z y) := fun w => hf.comp (measurable_const.prodMk (nx_along h z))
  calc _ = ∫⁻ w, ∫⁻ y, bel h w * (nrm D.Y (z ⬝ᵥ w) y * f w (D.nx h z y)) := lintegral_congr fun w => (lintegral_const_mul _ ((nrm_meas _ _).mul (m4 w))).symm
    _ = ∫⁻ y, ∫⁻ w, bel h w * (nrm D.Y (z ⬝ᵥ w) y * f w (D.nx h z y)) := lintegral_lintegral_swap (((bel_meas h).comp measurable_fst).mul (m1.mul m2)).aemeasurable
    _ = _ := lintegral_congr fun y => by
      have h1 : Measurable fun w => bel (D.nx h z y) w * f w (D.nx h z y) := (bel_meas _).mul (m3 _)
      rw [← lintegral_const_mul _ h1]
      exact lintegral_congr fun w => by rw [← mul_assoc, key, mul_assoc]

/-- What the mean has wrong is what the filter says. -/
lemma square (h : St k) (x : k → ℝ) (b : ℝ) : ∫⁻ w, bel h w * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) = ENNReal.ofReal ((x ⬝ᵥ h.1 - b) ^ 2 + x ⬝ᵥ spr h *ᵥ x) := by
  have hY2 : (0 : ℝ) < 1 ^ 2 := by norm_num
  have hs := Belief.spread_pos (φ := x) hY2 (spr_pos h)
  have h0 := form_nonneg (spr_pos h) x
  have mb : Measurable fun q : (k → ℝ) × ℝ => bel h q.1 * (nrm 1 (x ⬝ᵥ q.1) q.2 * ENNReal.ofReal ((q.2 - b) ^ 2)) := by
    have m1 : Measurable fun q : (k → ℝ) × ℝ => nrm 1 (x ⬝ᵥ q.1) q.2 := (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal
    have m2 : Measurable fun q : (k → ℝ) × ℝ => ENNReal.ofReal ((q.2 - b) ^ 2) := ((measurable_snd.sub_const b).pow_const 2).ennreal_ofReal
    exact ((bel_meas h).comp measurable_fst).mul (m1.mul m2)
  have hn : ∀ w : k → ℝ, Measurable fun y => nrm 1 (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2) := fun w => (nrm_meas _ _).mul ((measurable_id.sub_const b).pow_const 2).ennreal_ofReal
  have key : (∫⁻ w, bel h w * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2)) + ENNReal.ofReal (1 ^ 2) = ENNReal.ofReal ((x ⬝ᵥ h.1 - b) ^ 2 + x ⬝ᵥ spr h *ᵥ x) + ENNReal.ofReal (1 ^ 2) := by
    calc _ = ∫⁻ w, bel h w * (ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) + ENNReal.ofReal (1 ^ 2)) := by
          simp only [mul_add]
          rw [lintegral_add_right _ ((bel_meas h).mul_const _), lintegral_mul_const _ (bel_meas h), bel_one, one_mul]
      _ = ∫⁻ w, ∫⁻ y, bel h w * (nrm 1 (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2)) := lintegral_congr fun w => by
          rw [lintegral_const_mul _ (hn w), ← Memory.nrm_square hY2]; rfl
      _ = ∫⁻ y, ∫⁻ w, bel h w * (nrm 1 (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2)) := lintegral_lintegral_swap mb.aemeasurable
      _ = ∫⁻ y, ENNReal.ofReal (Belief.normal (x ⬝ᵥ h.1) (Belief.spread (1 ^ 2) (spr h) x) y) * ENNReal.ofReal ((y - b) ^ 2) := lintegral_congr fun y => by
          have hP1 := Belief.stepP_posDef (φ := x) hY2 (spr_pos h)
          have e : ∀ w, bel h w * (nrm 1 (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2)) = ENNReal.ofReal (Belief.normalVec (Belief.stepP (1 ^ 2) x (spr h)) (h.1 + (y - x ⬝ᵥ h.1) • Belief.gain (1 ^ 2) (spr h) x) w) * (ENNReal.ofReal (Belief.normal (x ⬝ᵥ h.1) (Belief.spread (1 ^ 2) (spr h) x) y) * ENNReal.ofReal ((y - b) ^ 2)) := fun w => by
            rw [← mul_assoc, ← mul_assoc, bel, nrm, ← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), Belief.normal_step hY2 (spr_pos h), mul_comm (Belief.normal _ _ _), ENNReal.ofReal_mul (normalVec_nonneg _ _ _)]
          obtain ⟨h1, h2⟩ := Belief.normalVec_integral hP1 (h.1 + (y - x ⬝ᵥ h.1) • Belief.gain (1 ^ 2) (spr h) x)
          simp only [e]
          rw [lintegral_mul_const _ (normalVec_cont _ _).measurable.ennreal_ofReal, ← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normalVec_nonneg _ _ _), h2, ENNReal.ofReal_one, one_mul]
      _ = _ := by
          rw [Memory.nrm_square hs, ← ENNReal.ofReal_add (sq_nonneg _) hs.le, ← ENNReal.ofReal_add (by positivity) hY2.le]
          congr 1; unfold Belief.spread; ring
  exact (ENNReal.add_left_inj ENNReal.ofReal_ne_top).1 key

/-- One act, by what is believed: what it falls short by, and what comes after by each later belief. -/
lemma lost_mean (hσ : ∀ t l, Measurable fun h => σ t h l) (n t h) : ∫⁻ w, bel h w * D.lost σ (n + 1) t w h =
    mid fun l => (∫⁻ w, bel h w * ENNReal.ofReal (D.short w (σ t h l))) + mid fun o => ∫⁻ y, ENNReal.ofReal (Belief.normal ((σ t h l + D.κ o) ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) (σ t h l + D.κ o)) y) * ∫⁻ w, bel (D.nx h (σ t h l + D.κ o) y) w * D.lost σ n (t + 1) w (D.nx h (σ t h l + D.κ o) y) := by
  have ml := lost_meas (D := D) hσ n (t + 1)
  have m0 : ∀ l o, Measurable fun w => ∫⁻ y, nrm D.Y ((σ t h l + D.κ o) ⬝ᵥ w) y * D.lost σ n (t + 1) w (D.nx h (σ t h l + D.κ o) y) := fun l o => by
    refine Measurable.lintegral_prod_right' (f := fun q : (k → ℝ) × ℝ => nrm D.Y ((σ t h l + D.κ o) ⬝ᵥ q.1) q.2 * D.lost σ n (t + 1) q.1 (D.nx h (σ t h l + D.κ o) q.2)) ?_
    exact (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal.mul (ml.comp (measurable_fst.prodMk ((nx_along h _).comp measurable_snd)))
  have m1 : ∀ l, Measurable fun w => bel h w * ENNReal.ofReal (D.short w (σ t h l)) := fun l => (bel_meas h).mul (short_meas measurable_id measurable_const)
  have m2 : ∀ l o, Measurable fun w => bel h w * ∫⁻ y, nrm D.Y ((σ t h l + D.κ o) ⬝ᵥ w) y * D.lost σ n (t + 1) w (D.nx h (σ t h l + D.κ o) y) := fun l o => (bel_meas h).mul (m0 l o)
  simp only [lost, go, ← mid_mul, mul_add]
  have m3 : ∀ l, Measurable fun w => bel h w * ENNReal.ofReal (D.short w (σ t h l)) + mid fun o => bel h w * ∫⁻ y, nrm D.Y ((σ t h l + D.κ o) ⬝ᵥ w) y * D.lost σ n (t + 1) w (D.nx h (σ t h l + D.κ o) y) := fun l => (m1 l).add (mid_meas (m2 l))
  rw [mid_int _ m3]
  congr 1; funext l
  rw [lintegral_add_left (m1 l), mid_int _ (m2 l)]
  congr 2; funext o
  exact bayes (f := D.lost σ n (t + 1)) ml h _
/-! ### One act: strays by lot against what they and the place itself tell -/

section Act
variable (D : Body k O)

/-- What the kicks tell, act by act: the mean of `κ κᵀ`. -/
noncomputable def W : Matrix k k ℝ := ∑ o, (1 / (Fintype.card O : ℝ)) • vecMulVec (D.κ o) (D.κ o)

lemma W_form (x : k → ℝ) : x ⬝ᵥ D.W *ᵥ x = lot fun o => (x ⬝ᵥ D.κ o) ^ 2 := by
  rw [W, sum_mulVec, dotProduct_sum, lot]
  refine sum_congr rfl fun o _ => ?_
  rw [smul_mulVec, vecMulVec_mulVec, dotProduct_smul, dotProduct_smul, smul_eq_mul]
  simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  rw [dotProduct_comm (D.κ o) x]; ring

/-- What `T` acts tell in the world `w`: its own best place and the kicks each time, and as much again as strays that come to `Y √T` in all. -/
noncomputable def seen (T : ℝ) (w : k → ℝ) : Matrix k k ℝ := T • (vecMulVec (D.E *ᵥ w) (D.E *ᵥ w) + D.W) + (√(8 * T) * D.Y) • D.E

lemma seen_form (T : ℝ) (w x : k → ℝ) : x ⬝ᵥ D.seen T w *ᵥ x = T * ((x ⬝ᵥ D.E *ᵥ w) ^ 2 + x ⬝ᵥ D.W *ᵥ x) + √(8 * T) * D.Y * (x ⬝ᵥ D.E *ᵥ x) := by
  rw [seen, add_mulVec, smul_mulVec, smul_mulVec, add_mulVec, dotProduct_add, dotProduct_smul, dotProduct_smul, dotProduct_add, vecMulVec_mulVec, dotProduct_smul, smul_eq_mul, smul_eq_mul]
  simp only [MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
  rw [dotProduct_comm (D.E *ᵥ w) x]; ring

lemma E_symm : D.Eᵀ = D.E := by simpa [conjTranspose_eq_transpose_of_trivial] using D.E_pos.isHermitian.eq

lemma W_symm : D.Wᵀ = D.W := by simp only [W, transpose_sum, transpose_smul, transpose_vecMulVec]

lemma seen_pos {T : ℝ} (hT : 0 < T) (w : k → ℝ) : (D.seen T w).PosDef := by
  have hY := D.hY
  refine PosDef.of_dotProduct_mulVec_pos ?_ fun x hx => ?_
  · rw [IsHermitian, conjTranspose_eq_transpose_of_trivial, seen, transpose_add, transpose_smul, transpose_smul, transpose_add, transpose_vecMulVec, W_symm, E_symm]
  · have h1 : 0 < x ⬝ᵥ D.E *ᵥ x := by simpa only [star_trivial] using D.E_pos.dotProduct_mulVec_pos hx
    have h2 : 0 ≤ x ⬝ᵥ D.W *ᵥ x := by rw [W_form]; exact lot_nonneg fun _ => sq_nonneg _
    rw [star_trivial, seen_form]; positivity

/-- How much the chance in the pay is raised by what isn't known, in the world `w`. -/
noncomputable def rough (S : Matrix k k ℝ) (β : ℝ) (w : k → ℝ) : ℝ := 1 + 3 * (Fintype.card k * ((D.E *ᵥ w) ⬝ᵥ S *ᵥ (D.E *ᵥ w)) + β) / D.Y ^ 2

/-- **What act `T` may lose in the world `w`.** -/
noncomputable def due (S : Matrix k k ℝ) (β T : ℝ) (w : k → ℝ) : ℝ := 4 * D.Y ^ 2 * D.rough S β w ^ 2 * (D.E * (D.seen T w)⁻¹).trace

/-- **Go where the mean says, and to a side by lot, by a root of what isn't known.** -/
noncomputable def coin (_ : ℕ) (h : St k) (ε : k → Bool) : k → ℝ := D.E *ᵥ (h.1 + h.2.1 *ᵥ fun j => sgn (ε j))

/-- **The price of going to `a`**: what it falls short of the mean's own best, and `T / 2` of what the write there will leave unknown. `T` is the acts done, this one with them. -/
noncomputable def score (T : ℝ) (h : St k) (a : k → ℝ) : ℝ := D.short h.1 a + T / 2 * lot fun o => (D.E * Belief.stepP (D.Y ^ 2) (a + D.κ o) (spr h)).trace

/-- Roots of `Q` and of `E` that go together. -/
lemma roots : ∃ H : Matrix k k ℝ, D.Q = Hᵀ * H ∧ D.E = (H * D.E)ᵀ * (H * D.E) := by
  obtain ⟨H, _, h1⟩ := Belief.exists_factor D.hQ
  refine ⟨H, h1, ?_⟩
  have hu := (Matrix.isUnit_iff_isUnit_det _).1 D.hQ.isUnit
  rw [transpose_mul, E_symm, Matrix.mul_assoc, ← Matrix.mul_assoc Hᵀ, ← h1, E, mul_nonsing_inv _ hu, Matrix.mul_one]

lemma short_eq {H : Matrix k k ℝ} (h : D.Q = Hᵀ * H) (w a : k → ℝ) : D.short w a = (∑ i, ((H * D.E) i ⬝ᵥ w - (H *ᵥ a) i) ^ 2) / 2 := by
  rw [short, h, root_form]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  have h1 : (H * D.E) i ⬝ᵥ w = H i ⬝ᵥ D.E *ᵥ w := by
    change ((H * D.E) *ᵥ w) i = (H *ᵥ (D.E *ᵥ w)) i
    rw [mulVec_mulVec]
  rw [dotProduct_sub, h1, show (H *ᵥ a) i = H i ⬝ᵥ a from rfl]; ring

/-- Means of sums of squares under the belief. -/
lemma _root_.Bamdp.FullBeliefAny.mean_sq {ι : Type*} [Fintype ι] (h : St k) (u : ι → k → ℝ) (b : ι → ℝ) {r c : ℝ} (hr : 0 ≤ r) (hc : 0 ≤ c) :
    ∫⁻ w, bel h w * ENNReal.ofReal (c + r * ∑ i, (u i ⬝ᵥ w - b i) ^ 2) = ENNReal.ofReal (c + r * ∑ i, ((u i ⬝ᵥ h.1 - b i) ^ 2 + u i ⬝ᵥ spr h *ᵥ u i)) := by
  have hn : ∀ i, 0 ≤ (u i ⬝ᵥ h.1 - b i) ^ 2 + u i ⬝ᵥ spr h *ᵥ u i := fun i => add_nonneg (sq_nonneg _) (form_nonneg (spr_pos h) _)
  have m1 : ∀ i, Measurable fun w : k → ℝ => bel h w * ENNReal.ofReal ((u i ⬝ᵥ w - b i) ^ 2) := fun i => (bel_meas h).mul ((((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).ennreal_ofReal)
  have e : ∀ w, bel h w * ENNReal.ofReal (c + r * ∑ i, (u i ⬝ᵥ w - b i) ^ 2) = bel h w * ENNReal.ofReal c + ENNReal.ofReal r * ∑ i, bel h w * ENNReal.ofReal ((u i ⬝ᵥ w - b i) ^ 2) := fun w => by
    rw [ENNReal.ofReal_add hc (by positivity), ENNReal.ofReal_mul hr, ENNReal.ofReal_sum_of_nonneg fun i _ => sq_nonneg _, mul_add, ← mul_sum]; ring
  simp only [e]
  rw [lintegral_add_left ((bel_meas h).mul_const _), lintegral_mul_const _ (bel_meas h), bel_one, one_mul, lintegral_const_mul _ (Finset.measurable_sum _ fun i _ => m1 i), lintegral_finsetSum _ fun i _ => m1 i,
    ENNReal.ofReal_add hc (mul_nonneg hr (sum_nonneg fun i _ => hn i)), ENNReal.ofReal_mul hr, ENNReal.ofReal_sum_of_nonneg fun i _ => hn i]
  simp only [square]

lemma short_mean (h : St k) (a : k → ℝ) : ∫⁻ w, bel h w * ENNReal.ofReal (D.short w a) = ENNReal.ofReal (D.short h.1 a + (D.E * spr h).trace / 2) := by
  obtain ⟨H, h1, h2⟩ := D.roots
  have e : ∀ w, D.short w a = 0 + 1 / 2 * ∑ i, ((H * D.E) i ⬝ᵥ w - (H *ᵥ a) i) ^ 2 := fun w => by rw [D.short_eq h1]; ring
  simp only [e]
  refine (mean_sq h (fun i => (H * D.E) i) (H *ᵥ a) (by norm_num) le_rfl).trans ?_
  congr 1
  have h3 := tr_form (H * D.E) (spr h)
  rw [← h2] at h3
  rw [h3, sum_add_distrib]; ring

/-- Signs along a root. -/
lemma _root_.Bamdp.FullBeliefAny.along (F : Matrix k k ℝ) (u : k → ℝ) (a : ℝ) : toss (fun ε => (a + u ⬝ᵥ F *ᵥ fun j => sgn (ε j)) ^ 2) = a ^ 2 + u ⬝ᵥ (F * Fᵀ) *ᵥ u := by
  have h1 := toss_sq a (u ᵥ* F)
  have e : ∀ ε : k → Bool, u ⬝ᵥ F *ᵥ (fun j => sgn (ε j)) = ∑ j, (u ᵥ* F) j * sgn (ε j) := fun ε => by rw [dotProduct_mulVec]; rfl
  simp only [e]
  rw [h1, ← mulVec_mulVec, dotProduct_mulVec, mulVec_transpose]
  congr 1; exact sum_congr rfl fun j _ => sq _

/-- The strays by lot cost as much as the belief has wrong. -/
lemma coin_cost (t : ℕ) (h : St k) : toss (fun ε => D.short h.1 (D.coin t h ε)) = (D.E * spr h).trace / 2 := by
  obtain ⟨H, h1, h2⟩ := D.roots
  have e : ∀ ε : k → Bool, D.short h.1 (D.coin t h ε) = 1 / 2 * ∑ i, (0 + (H * D.E) i ⬝ᵥ h.2.1 *ᵥ fun j => sgn (ε j)) ^ 2 := fun ε => by
    rw [D.short_eq h1, div_eq_inv_mul, one_div]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    have h3 : ∀ x : k → ℝ, (H *ᵥ D.E *ᵥ x) i = (H * D.E) i ⬝ᵥ x := fun x => by rw [mulVec_mulVec]; rfl
    rw [coin, h3, dotProduct_add]; ring
  simp only [e]
  rw [toss_mul, toss_sum]
  simp only [along]
  rw [h2, ← h2, spr, h2, tr_form, ← h2]; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_add]; ring
/-- The mean of `rough` under the belief, `J` a root of `S`. -/
noncomputable def rbar (J : Matrix k k ℝ) (β : ℝ) (h : St k) : ℝ := (1 + 3 * β / D.Y ^ 2) + 3 * Fintype.card k / D.Y ^ 2 * ∑ i, (((J * D.E) i ⬝ᵥ h.1 - 0) ^ 2 + (J * D.E) i ⬝ᵥ spr h *ᵥ (J * D.E) i)

lemma row_mul (J : Matrix k k ℝ) (x : k → ℝ) (i : k) : (J *ᵥ D.E *ᵥ x) i = (J * D.E) i ⬝ᵥ x := by rw [mulVec_mulVec]; rfl

variable {D} {S J : Matrix k k ℝ} {β : ℝ}

lemma rough_eq (hJ : S = Jᵀ * J) (w : k → ℝ) : D.rough S β w = (1 + 3 * β / D.Y ^ 2) + 3 * Fintype.card k / D.Y ^ 2 * ∑ i, ((J * D.E) i ⬝ᵥ w - 0) ^ 2 := by
  have h1 : (D.E *ᵥ w) ⬝ᵥ S *ᵥ (D.E *ᵥ w) = ∑ i, ((J * D.E) i ⬝ᵥ w - 0) ^ 2 := by
    rw [hJ, root_form]
    refine sum_congr rfl fun i _ => ?_
    rw [← D.row_mul, sub_zero]; rfl
  rw [rough, h1]; ring

lemma rough_mean (hβ : 0 ≤ β) (hJ : S = Jᵀ * J) (h : St k) : ∫⁻ w, bel h w * ENNReal.ofReal (D.rough S β w) = ENNReal.ofReal (D.rbar J β h) := by
  simp only [rough_eq hJ]
  exact mean_sq h (fun i => (J * D.E) i) (fun _ => 0) (by positivity) (by positivity)

lemma rbar_one (hβ : 0 ≤ β) (h : St k) : 1 ≤ D.rbar J β h := by
  have h1 : 0 ≤ ∑ i, (((J * D.E) i ⬝ᵥ h.1 - 0) ^ 2 + (J * D.E) i ⬝ᵥ spr h *ᵥ (J * D.E) i) := sum_nonneg fun i _ => add_nonneg (sq_nonneg _) (form_nonneg (spr_pos h) _)
  have h2 : 0 ≤ 3 * β / D.Y ^ 2 := by positivity
  have h3 : 0 ≤ 3 * Fintype.card k / D.Y ^ 2 * ∑ i, (((J * D.E) i ⬝ᵥ h.1 - 0) ^ 2 + (J * D.E) i ⬝ᵥ spr h *ᵥ (J * D.E) i) := mul_nonneg (by positivity) h1
  unfold rbar; linarith

/-- The chance a pay is seen through, wherever the coins and the kick bring it. -/
lemma spread_le [Nonempty k] (hJ : S = Jᵀ * J) (hβ : ∀ o, D.κ o ⬝ᵥ S *ᵥ D.κ o ≤ β) (h : St k) (hS : ∀ x, x ⬝ᵥ spr h *ᵥ x ≤ x ⬝ᵥ S *ᵥ x) (t : ℕ) (ε : k → Bool) (o : O) :
    D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o) ≤ D.Y ^ 2 * D.rbar J β h := by
  have hv := D.v_pos
  have hd : (1 : ℝ) ≤ Fintype.card k := by exact_mod_cast Fintype.card_pos
  set u : k → k → ℝ := fun i => (J * D.E) i with hu
  set s : k → ℝ := fun j => sgn (ε j) with hs
  have b1 : ∀ i, (u i ⬝ᵥ h.2.1 *ᵥ s) ^ 2 ≤ Fintype.card k * (u i ⬝ᵥ spr h *ᵥ u i) := fun i => by
    have e1 : u i ⬝ᵥ spr h *ᵥ u i = ∑ j, (u i ᵥ* h.2.1) j ^ 2 := by
      rw [spr, ← mulVec_mulVec, dotProduct_mulVec, mulVec_transpose]; exact sum_congr rfl fun j _ => (sq _).symm
    have e2 : ∑ j, s j ^ 2 = Fintype.card k := by
      rw [sum_congr rfl fun j _ => (by rw [hs, sq, sgn_sq] : s j ^ 2 = 1)]; simp
    rw [dotProduct_mulVec, e1, ← e2, mul_comm]
    exact sum_mul_sq_le_sq_mul_sq univ _ _
  have b2 : ∀ i, (J *ᵥ (D.coin t h ε + D.κ o)) i ^ 2 ≤ 3 * (Fintype.card k * ((u i ⬝ᵥ h.1 - 0) ^ 2 + u i ⬝ᵥ spr h *ᵥ u i) + (J *ᵥ D.κ o) i ^ 2) := fun i => by
    have e : (J *ᵥ (D.coin t h ε + D.κ o)) i = u i ⬝ᵥ h.1 + u i ⬝ᵥ h.2.1 *ᵥ s + (J *ᵥ D.κ o) i := by
      rw [mulVec_add, Pi.add_apply, coin, D.row_mul, dotProduct_add]
    rw [e]
    have h1 := b1 i
    have h2 : (u i ⬝ᵥ h.1) ^ 2 ≤ Fintype.card k * (u i ⬝ᵥ h.1) ^ 2 := le_mul_of_one_le_left (sq_nonneg _) hd
    nlinarith [sq_nonneg (u i ⬝ᵥ h.1 - u i ⬝ᵥ h.2.1 *ᵥ s), sq_nonneg (u i ⬝ᵥ h.1 - (J *ᵥ D.κ o) i), sq_nonneg (u i ⬝ᵥ h.2.1 *ᵥ s - (J *ᵥ D.κ o) i)]
  have b3 : (D.coin t h ε + D.κ o) ⬝ᵥ S *ᵥ (D.coin t h ε + D.κ o) = ∑ i, (J *ᵥ (D.coin t h ε + D.κ o)) i ^ 2 := by rw [hJ, root_form]; rfl
  have b4 : D.κ o ⬝ᵥ S *ᵥ D.κ o = ∑ i, (J *ᵥ D.κ o) i ^ 2 := by rw [hJ, root_form]; rfl
  have b5 := sum_le_sum fun i (_ : i ∈ univ) => b2 i
  rw [← b3, ← mul_sum, sum_add_distrib, ← mul_sum, ← b4] at b5
  have e : D.Y ^ 2 * D.rbar J β h = D.Y ^ 2 + 3 * β + 3 * (Fintype.card k * ∑ i, ((u i ⬝ᵥ h.1 - 0) ^ 2 + u i ⬝ᵥ spr h *ᵥ u i)) := by
    have e1 : ∀ Z : ℝ, D.Y ^ 2 * ((1 + 3 * β / D.Y ^ 2) + 3 * Fintype.card k / D.Y ^ 2 * Z) = D.Y ^ 2 + 3 * β + 3 * (Fintype.card k * Z) := fun Z => by have := D.hY.ne'; field_simp
    exact e1 _
  rw [e]
  linarith [hS (D.coin t h ε + D.κ o), hβ o]

/-- What the coins, the kicks and the mean's own place tell of `x`, in the mean over the lots. -/
lemma told (h : St k) (t : ℕ) (x : k → ℝ) : toss (fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2) = (x ⬝ᵥ D.E *ᵥ h.1) ^ 2 + (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) + x ⬝ᵥ D.W *ᵥ x := by
  have e : ∀ ε, (lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2) = (x ⬝ᵥ D.E *ᵥ h.1 + (D.E *ᵥ x) ⬝ᵥ h.2.1 *ᵥ fun j => sgn (ε j)) ^ 2 + x ⬝ᵥ D.W *ᵥ x := fun ε => by
    set a := x ⬝ᵥ D.E *ᵥ h.1 + (D.E *ᵥ x) ⬝ᵥ h.2.1 *ᵥ fun j => sgn (ε j) with ha
    have h1 : ∀ o, ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2 = (a ^ 2 + (2 * a) * (x ⬝ᵥ D.κ o)) + (x ⬝ᵥ D.κ o) ^ 2 := fun o => by
      have : D.coin t h ε ⬝ᵥ x = a := by
        rw [dotProduct_comm, coin, mulVec_add, dotProduct_add, ha]; congr 1
        rw [dotProduct_mulVec, ← mulVec_transpose, E_symm]
      rw [add_dotProduct, this, dotProduct_comm (D.κ o)]; ring
    simp only [h1]
    rw [lot_add, lot_add, lot_const, lot_mul, ← W_form]
    have h2 : (lot fun o => x ⬝ᵥ D.κ o) = 0 := by rw [lot, ← mul_sum, ← dotProduct_sum, D.even]; simp
    rw [h2]; ring
  simp only [e]
  rw [toss_add, toss_const, along]; rfl

/-- One row: what is unknown along `e`, less what the act tells of it. -/
lemma row [Nonempty k] (hJ : S = Jᵀ * J) (hβ0 : 0 ≤ β) (hβ : ∀ o, D.κ o ⬝ᵥ S *ᵥ D.κ o ≤ β) (h : St k) (hS : ∀ x, x ⬝ᵥ spr h *ᵥ x ≤ x ⬝ᵥ S *ᵥ x) (t : ℕ) {T : ℝ} (hT : 0 < T) (e : k → ℝ) :
    3 / 2 * (e ⬝ᵥ spr h *ᵥ e) - T / 2 * toss (fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ e) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)))
      ≤ 2 * (e ⬝ᵥ spr h *ᵥ e) - (4 * D.Y ^ 2 * D.rbar J β h)⁻¹ * (T * (((spr h *ᵥ e) ⬝ᵥ D.E *ᵥ h.1) ^ 2 + (D.E *ᵥ (spr h *ᵥ e)) ⬝ᵥ spr h *ᵥ (D.E *ᵥ (spr h *ᵥ e)) + (spr h *ᵥ e) ⬝ᵥ D.W *ᵥ (spr h *ᵥ e)) + √(8 * T) * D.Y * ((spr h *ᵥ e) ⬝ᵥ D.E *ᵥ (spr h *ᵥ e))) := by
  have hv := D.v_pos
  have hY := D.hY
  have hr := rbar_one (D := D) (J := J) hβ0 h
  set r := D.rbar J β h with hr'
  set x := spr h *ᵥ e with hx
  set N := (x ⬝ᵥ D.E *ᵥ h.1) ^ 2 + (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) + x ⬝ᵥ D.W *ᵥ x with hN
  have r0 : 0 < r := by linarith
  have h1 : (D.Y ^ 2 * r)⁻¹ * N ≤ toss (fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ x) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o))) := by
    rw [hN, ← told h t x, ← toss_mul]
    refine toss_le fun ε => ?_
    rw [← lot_mul]
    refine lot_le fun o => ?_
    rw [inv_mul_eq_div]
    exact div_le_div_of_nonneg_left (sq_nonneg _) (by have := form_nonneg (spr_pos h) (D.coin t h ε + D.κ o); linarith) (spread_le hJ hβ h hS t ε o)
  -- the strays as a square
  set q := x ⬝ᵥ D.E *ᵥ x with hq
  have q0 : 0 ≤ q := form_nonneg D.E_pos x
  set A := (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) with hA
  have hAN : A ≤ N := by
    have : 0 ≤ x ⬝ᵥ D.W *ᵥ x := by rw [W_form]; exact lot_nonneg fun _ => sq_nonneg _
    have := sq_nonneg (x ⬝ᵥ D.E *ᵥ h.1); linarith
  set μ := √(2 * (D.Y ^ 2 * r) / T) with hμ
  have μ2 : μ ^ 2 = 2 * (D.Y ^ 2 * r) / T := Real.sq_sqrt (by positivity)
  have h2 : 2 * μ * q - μ ^ 2 * (e ⬝ᵥ x) ≤ A := by
    have h3 := form_nonneg (spr_pos h) (D.E *ᵥ x - μ • e)
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, ← hA, ← hx, symm_form (spr_pos h) (D.E *ᵥ x) e, ← hx, dotProduct_comm (D.E *ᵥ x) x, ← hq] at h3
    simp only [smul_eq_mul] at h3
    linarith
  have h3 : √(8 * T) * D.Y ≤ 2 * T * μ := by
    refine le_of_sq_le_sq ?_ (by positivity) 
    rw [mul_pow, Real.sq_sqrt (by positivity), mul_pow, μ2]
    have : (2 * T) ^ 2 * (2 * (D.Y ^ 2 * r) / T) = 8 * T * D.Y ^ 2 * r := by field_simp; ring
    rw [this]; exact le_mul_of_one_le_right (by positivity) hr
  have h4 : √(8 * T) * D.Y * q ≤ 2 * T * μ * q := mul_le_mul_of_nonneg_right h3 q0
  have h5 : T * (μ ^ 2 * (e ⬝ᵥ x)) = 2 * (D.Y ^ 2 * r) * (e ⬝ᵥ x) := by rw [μ2]; field_simp
  set R := D.Y ^ 2 * r with hR
  have R0 : 0 < R := by positivity
  have h6 : T * N + √(8 * T) * D.Y * q ≤ 2 * T * N + 2 * R * (e ⬝ᵥ x) := by nlinarith [mul_le_mul_of_nonneg_left h2 hT.le, mul_le_mul_of_nonneg_left hAN hT.le]
  have h7 : (4 * R)⁻¹ * (T * N + √(8 * T) * D.Y * q) ≤ T / 2 * (R⁻¹ * N) + 1 / 2 * (e ⬝ᵥ x) := by
    calc _ ≤ (4 * R)⁻¹ * (2 * T * N + 2 * R * (e ⬝ᵥ x)) := mul_le_mul_of_nonneg_left h6 (by positivity)
      _ = _ := by field_simp; ring
  have h8 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ T / 2)
  rw [show 4 * D.Y ^ 2 * r = 4 * R by rw [hR]; ring]
  linarith

lemma ofReal_sub_le {a b : ℝ} (hb : 0 ≤ b) {I : ℝ≥0∞} (h : ENNReal.ofReal a ≤ I + ENNReal.ofReal b) : ENNReal.ofReal (a - b) ≤ I := by
  rw [ENNReal.ofReal_sub _ hb]; exact tsub_le_iff_right.2 h

/-- One row against the worlds: a lead in the mean over the belief is no more than the leads world by world. -/
lemma row_int (hJ : S = Jᵀ * J) (hβ0 : 0 ≤ β) (h : St k) {T : ℝ} (hT : 0 < T) (e : k → ℝ) :
    ENNReal.ofReal (2 * (e ⬝ᵥ spr h *ᵥ e) - (4 * D.Y ^ 2 * D.rbar J β h)⁻¹ * (T * (((spr h *ᵥ e) ⬝ᵥ D.E *ᵥ h.1) ^ 2 + (D.E *ᵥ (spr h *ᵥ e)) ⬝ᵥ spr h *ᵥ (D.E *ᵥ (spr h *ᵥ e)) + (spr h *ᵥ e) ⬝ᵥ D.W *ᵥ (spr h *ᵥ e)) + √(8 * T) * D.Y * ((spr h *ᵥ e) ⬝ᵥ D.E *ᵥ (spr h *ᵥ e))))
      ≤ ∫⁻ w, bel h w * ENNReal.ofReal (4 * D.Y ^ 2 * D.rough S β w ^ 2 * (e ⬝ᵥ (D.seen T w)⁻¹ *ᵥ e)) := by
  have hv := D.v_pos
  have hY := D.hY
  have hr := rbar_one (D := D) (J := J) hβ0 h
  set r := D.rbar J β h with hr'
  set x := spr h *ᵥ e with hx
  have r0 : 0 < r := by linarith
  have ex : 0 ≤ e ⬝ᵥ x := form_nonneg (spr_pos h) e
  have W0 : 0 ≤ x ⬝ᵥ D.W *ᵥ x := by rw [W_form]; exact lot_nonneg fun _ => sq_nonneg _
  have q0 : 0 ≤ x ⬝ᵥ D.E *ᵥ x := form_nonneg D.E_pos x
  have A0 : 0 ≤ (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) := form_nonneg (spr_pos h) _
  set γ := (4 * D.Y ^ 2 * r)⁻¹ with hγ
  have g0 : 0 < γ := by positivity
  have flip : ∀ w : k → ℝ, x ⬝ᵥ D.E *ᵥ w = (D.E *ᵥ x) ⬝ᵥ w := fun w => by rw [dotProduct_mulVec, ← mulVec_transpose, E_symm]
  -- the form of `seen` at `x`, in the mean over the belief
  have m1 : ∫⁻ w, bel h w * ENNReal.ofReal (4 * D.Y ^ 2 * γ ^ 2 * (x ⬝ᵥ D.seen T w *ᵥ x)) = ENNReal.ofReal (4 * D.Y ^ 2 * γ ^ 2 * (T * ((x ⬝ᵥ D.E *ᵥ h.1) ^ 2 + (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) + x ⬝ᵥ D.W *ᵥ x) + √(8 * T) * D.Y * (x ⬝ᵥ D.E *ᵥ x))) := by
    have e1 : ∀ w, 4 * D.Y ^ 2 * γ ^ 2 * (x ⬝ᵥ D.seen T w *ᵥ x) = 4 * D.Y ^ 2 * γ ^ 2 * (T * (x ⬝ᵥ D.W *ᵥ x) + √(8 * T) * D.Y * (x ⬝ᵥ D.E *ᵥ x)) + 4 * D.Y ^ 2 * γ ^ 2 * T * ∑ _i : Unit, ((D.E *ᵥ x) ⬝ᵥ w - 0) ^ 2 := fun w => by
      rw [seen_form, flip w]; simp only [univ_unique, sum_singleton, sub_zero]; ring
    simp only [e1]
    refine (mean_sq h (fun _ : Unit => D.E *ᵥ x) (fun _ => 0) (by positivity) (by positivity)).trans ?_
    congr 1; rw [flip h.1]; simp only [univ_unique, sum_singleton, sub_zero]; ring
  have m2 := rough_mean (D := D) hβ0 hJ h
  have pt : ∀ w, ENNReal.ofReal (8 * D.Y ^ 2 * γ * (e ⬝ᵥ x)) * (bel h w * ENNReal.ofReal (D.rough S β w)) ≤ bel h w * ENNReal.ofReal (4 * D.Y ^ 2 * D.rough S β w ^ 2 * (e ⬝ᵥ (D.seen T w)⁻¹ *ᵥ e)) + bel h w * ENNReal.ofReal (4 * D.Y ^ 2 * γ ^ 2 * (x ⬝ᵥ D.seen T w *ᵥ x)) := fun w => by
    have h1 := upto (D.seen_pos hT w) (D.rough S β w • e) (γ • x)
    rw [mulVec_smul, mulVec_smul, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, smul_dotProduct, dotProduct_smul] at h1
    simp only [smul_eq_mul] at h1
    rw [← mul_add, mul_left_comm, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (mul_nonneg (by positivity) (form_nonneg (D.seen_pos hT w).inv e)) (mul_nonneg (by positivity) (form_nonneg (D.seen_pos hT w) x))]
    refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
    nlinarith [mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 4 * D.Y ^ 2)]
  have mr : Measurable fun w => bel h w * ENNReal.ofReal (D.rough S β w) := by
    have h1 : Measurable fun w : k → ℝ => D.E *ᵥ w := meas_mulVec measurable_const measurable_id
    exact (bel_meas h).mul (((((meas_dot h1 (meas_mulVec measurable_const h1)).const_mul _).add_const _).const_mul _).div_const _ |>.const_add _).ennreal_ofReal
  have ms : Measurable fun w => bel h w * ENNReal.ofReal (4 * D.Y ^ 2 * γ ^ 2 * (x ⬝ᵥ D.seen T w *ᵥ x)) := by
    have h1 : Measurable fun w : k → ℝ => D.E *ᵥ w := meas_mulVec measurable_const measurable_id
    simp only [seen_form]
    exact (bel_meas h).mul (((((((meas_dot measurable_const h1).pow_const 2).add_const _).const_mul _).add_const _).const_mul _).ennreal_ofReal)
  have key := lintegral_mono (μ := volume) pt
  rw [lintegral_const_mul _ mr, lintegral_add_right _ ms, m1, m2, ← ENNReal.ofReal_mul (by positivity)] at key
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (ofReal_sub_le (by positivity) key)
  set B := T * ((x ⬝ᵥ D.E *ᵥ h.1) ^ 2 + (D.E *ᵥ x) ⬝ᵥ spr h *ᵥ (D.E *ᵥ x) + x ⬝ᵥ D.W *ᵥ x) + √(8 * T) * D.Y * (x ⬝ᵥ D.E *ᵥ x) with hB
  have B0 : 0 ≤ B := by positivity
  have h1 : 8 * D.Y ^ 2 * γ * (e ⬝ᵥ x) * r = 2 * (e ⬝ᵥ x) := by rw [hγ]; field_simp; ring
  have h2 : 4 * D.Y ^ 2 * γ ^ 2 * B ≤ γ * B := by
    have : 4 * D.Y ^ 2 * γ ^ 2 = γ * r⁻¹ := by rw [hγ]; field_simp
    rw [this, mul_assoc]
    exact mul_le_mul_of_nonneg_left (mul_le_of_le_one_left B0 (inv_le_one_of_one_le₀ hr)) g0.le
  linarith
variable (D) in
/-- Products with `E`, row by row of a root. -/
lemma rows : ∃ g : k → k → ℝ, ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i := by
  obtain ⟨H, _, hG⟩ := D.roots
  exact ⟨fun i => (H * D.E) i, fun C => by rw [← tr_form, ← hG]⟩

lemma tr_step {G : k → k → ℝ} (hG : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, G i ⬝ᵥ C *ᵥ G i) (h : St k) (z : k → ℝ) :
    (D.E * Belief.stepP (D.Y ^ 2) z (spr h)).trace = (D.E * spr h).trace - ∑ i, (z ⬝ᵥ spr h *ᵥ G i) ^ 2 / (D.Y ^ 2 + z ⬝ᵥ spr h *ᵥ z) := by
  rw [hG, hG, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => step_eq (spr_pos h) z _

lemma tr_nn (h : St k) : 0 ≤ (D.E * spr h).trace := by
  obtain ⟨G, hG⟩ := D.rows
  rw [hG]; exact sum_nonneg fun i _ => form_nonneg (spr_pos h) _

lemma due_row {G : k → k → ℝ} (hG : ∀ C : Matrix k k ℝ, (D.E * C).trace = ∑ i, G i ⬝ᵥ C *ᵥ G i) (T : ℝ) (w : k → ℝ) : D.due S β T w = ∑ i, 4 * D.Y ^ 2 * D.rough S β w ^ 2 * (G i ⬝ᵥ (D.seen T w)⁻¹ *ᵥ G i) := by
  rw [due, ← mul_sum, hG]

lemma seen_meas (T : ℝ) : Measurable (D.seen T) := by
  have h1 : Measurable fun w : k → ℝ => D.E *ᵥ w := meas_mulVec measurable_const measurable_id
  refine meas_matrix fun i j => ?_
  simp only [seen, Matrix.add_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
  exact ((((((measurable_pi_apply i).comp h1).mul ((measurable_pi_apply j).comp h1)).add_const _).const_mul _).add_const _)

lemma rough_meas : Measurable (D.rough S β) := by
  have h1 : Measurable fun w : k → ℝ => D.E *ᵥ w := meas_mulVec measurable_const measurable_id
  exact ((((meas_dot h1 (meas_mulVec measurable_const h1)).const_mul _).add_const _).const_mul _).div_const _ |>.const_add _

lemma form_meas {T : ℝ} (e : k → ℝ) : Measurable fun w => ENNReal.ofReal (4 * D.Y ^ 2 * D.rough S β w ^ 2 * (e ⬝ᵥ (D.seen T w)⁻¹ *ᵥ e)) :=
  (((rough_meas.pow_const 2).const_mul _).mul (meas_dot measurable_const (meas_mulVec (meas_inv (seen_meas T)) measurable_const))).ennreal_ofReal

lemma due_meas (T : ℝ) : Measurable fun w => ENNReal.ofReal (D.due S β T w) := by
  obtain ⟨G, hG⟩ := D.rows
  have h1 : ∀ i, Measurable fun w => 4 * D.Y ^ 2 * D.rough S β w ^ 2 * (G i ⬝ᵥ (D.seen T w)⁻¹ *ᵥ G i) := fun i =>
    ((rough_meas.pow_const 2).const_mul _).mul (meas_dot measurable_const (meas_mulVec (meas_inv (seen_meas T)) measurable_const))
  simp only [due_row hG]
  exact (Finset.measurable_sum _ fun i _ => h1 i).ennreal_ofReal

lemma ofReal_sum_le {ι : Type*} (s : Finset ι) (f : ι → ℝ) : ENNReal.ofReal (∑ i ∈ s, f i) ≤ ∑ i ∈ s, ENNReal.ofReal (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih => rw [sum_insert ha, sum_insert ha]; exact ENNReal.ofReal_add_le.trans (add_le_add le_rfl ih)

/-- **One act of the coins**: what it costs and what is left unknown after it, against what was unknown and what the worlds may lose. -/
lemma act [Nonempty k] (hJ : S = Jᵀ * J) (hβ0 : 0 ≤ β) (hβ : ∀ o, D.κ o ⬝ᵥ S *ᵥ D.κ o ≤ β) (h : St k) (hS : ∀ x, x ⬝ᵥ spr h *ᵥ x ≤ x ⬝ᵥ S *ᵥ x) (t : ℕ) :
    ENNReal.ofReal (toss (fun ε => D.score (t + 1) h (D.coin t h ε)) + (D.E * spr h).trace / 2) ≤ ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * ENNReal.ofReal (D.due S β (t + 1) w) := by
  obtain ⟨G, hG⟩ := D.rows
  have hT : (0 : ℝ) < t + 1 := by positivity
  set F : k → ℝ := fun i => toss fun ε => lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ G i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)) with hF
  have e1 : toss (fun ε => D.score (t + 1) h (D.coin t h ε)) = (D.E * spr h).trace / 2 + (t + 1) / 2 * ((D.E * spr h).trace - ∑ i, F i) := by
    have h1 : ∀ ε, D.score (t + 1) h (D.coin t h ε) = D.short h.1 (D.coin t h ε) + (t + 1) / 2 * ((D.E * spr h).trace + (-1) * ∑ i, lot fun o => ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ G i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o))) := fun ε => by
      rw [score, ← lot_sum]
      congr 2
      rw [show (lot fun o => (D.E * Belief.stepP (D.Y ^ 2) (D.coin t h ε + D.κ o) (spr h)).trace) = lot fun o => (D.E * spr h).trace + (-1) * ∑ i, ((D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ G i) ^ 2 / (D.Y ^ 2 + (D.coin t h ε + D.κ o) ⬝ᵥ spr h *ᵥ (D.coin t h ε + D.κ o)) from by congr 1; funext o; rw [tr_step hG]; ring]
      rw [lot_add, lot_const, lot_mul]
    simp only [h1]
    rw [toss_add, coin_cost, toss_mul, toss_add, toss_const, toss_mul, toss_sum]; ring
  have e2 : toss (fun ε => D.score (t + 1) h (D.coin t h ε)) + (D.E * spr h).trace / 2 = t / 2 * (D.E * spr h).trace + ∑ i, (3 / 2 * (G i ⬝ᵥ spr h *ᵥ G i) - (t + 1) / 2 * F i) := by
    have h2 := hG (spr h)
    rw [e1, sum_sub_distrib, ← mul_sum, ← mul_sum, ← h2]; ring
  rw [e2]
  refine ENNReal.ofReal_add_le.trans (add_le_add le_rfl ?_)
  calc _ ≤ ∑ i, ENNReal.ofReal (3 / 2 * (G i ⬝ᵥ spr h *ᵥ G i) - (t + 1) / 2 * F i) := ofReal_sum_le _ _
    _ ≤ ∑ i, ∫⁻ w, bel h w * ENNReal.ofReal (4 * D.Y ^ 2 * D.rough S β w ^ 2 * (G i ⬝ᵥ (D.seen (t + 1) w)⁻¹ *ᵥ G i)) := sum_le_sum fun i _ => (ENNReal.ofReal_le_ofReal (row hJ hβ0 hβ h hS t hT (G i))).trans (row_int hJ hβ0 h hT (G i))
    _ = _ := by
      have m : ∀ i, Measurable fun w => bel h w * ENNReal.ofReal (4 * D.Y ^ 2 * D.rough S β w ^ 2 * (G i ⬝ᵥ (D.seen (t + 1) w)⁻¹ *ᵥ G i)) := fun i => (bel_meas h).mul (form_meas _)
      rw [← lintegral_finsetSum _ fun i _ => m i]
      refine lintegral_congr fun w => ?_
      rw [due_row hG, ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (by have := D.hY; positivity) (form_nonneg (D.seen_pos hT w).inv _), mul_sum]

/-- An agent no worse than the coins by the one price, at every record. -/
def Fair (D : Body k O) (σ : ℕ → St k → L → k → ℝ) : Prop := ∀ (t : ℕ) h, (lot fun l => D.score (t + 1) h (σ t h l)) ≤ toss fun ε => D.score (t + 1) h (D.coin t h ε)

lemma short_nn (w a : k → ℝ) : 0 ≤ D.short w a := div_nonneg (form_nonneg D.hQ _) (by norm_num)

lemma mid_lot {ι : Type*} [Fintype ι] [Nonempty ι] {F : ι → ℝ} (h : ∀ i, 0 ≤ F i) : mid (fun i => ENNReal.ofReal (F i)) = ENNReal.ofReal (lot F) := by
  rw [lot, ENNReal.ofReal_sum_of_nonneg fun i _ => mul_nonneg (by positivity) (h i), mid]
  refine sum_congr rfl fun i _ => ?_
  rw [ENNReal.ofReal_mul (by positivity), one_div, ENNReal.ofReal_inv_of_pos (by exact_mod_cast Fintype.card_pos), ENNReal.ofReal_natCast]

variable {σ : ℕ → St k → L → k → ℝ}

/-- What the worlds may lose is not changed by an act: the belief's mean of it stays. -/
lemma stays {R : (k → ℝ) → ℝ≥0∞} (hR : Measurable R) (h z) :
    ∫⁻ y, ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ∫⁻ w, bel (D.nx h z y) w * R w = ∫⁻ w, bel h w * R w := by
  rw [← bayes (f := fun w _ => R w) (hR.comp measurable_fst) h z]
  refine lintegral_congr fun w => ?_
  rw [lintegral_mul_const _ (nrm_meas _ _), nrm_one D.hY, one_mul]

/-- **The potential**: from any record, what is lost is no more than half of what is unknown for each act done, and what each world may lose. -/
theorem fair_from [Nonempty k] (hS : S.PosDef) (hβ : ∀ o, D.κ o ⬝ᵥ S *ᵥ D.κ o ≤ β) (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : D.Fair σ) (n) : ∀ t h, (∀ x, x ⬝ᵥ spr h *ᵥ x ≤ x ⬝ᵥ S *ᵥ x) →
    ∫⁻ w, bel h w * D.lost σ n t w h ≤ ENNReal.ofReal (t / 2 * (D.E * spr h).trace) + ∫⁻ w, bel h w * ∑ s ∈ range n, ENNReal.ofReal (D.due S β ((t + s : ℕ) + 1) w) := by
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor hS
  have hβ0 : 0 ≤ β := (form_nonneg hS _).trans (hβ (Classical.arbitrary O))
  induction n with
  | zero => intro t h _; simp [lost]
  | succ n ih =>
    intro t h hle
    set R : (k → ℝ) → ℝ≥0∞ := fun w => ∑ s ∈ range n, ENNReal.ofReal (D.due S β ((t + 1 + s : ℕ) + 1) w) with hR
    have mR : Measurable R := Finset.measurable_sum _ fun s _ => due_meas _
    rw [lost_mean hσ]
    have step : ∀ l o, ∫⁻ y, ENNReal.ofReal (Belief.normal ((σ t h l + D.κ o) ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) (σ t h l + D.κ o)) y) * ∫⁻ w, bel (D.nx h (σ t h l + D.κ o) y) w * D.lost σ n (t + 1) w (D.nx h (σ t h l + D.κ o) y)
        ≤ ENNReal.ofReal ((t + 1) / 2 * (D.E * Belief.stepP (D.Y ^ 2) (σ t h l + D.κ o) (spr h)).trace) + ∫⁻ w, bel h w * R w := fun l o => by
      set z := σ t h l + D.κ o with hz
      have hs := Belief.spread_pos (φ := z) D.v_pos (spr_pos h)
      have mn : Measurable fun y => ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal
      have one : ∫⁻ y, ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) = 1 := by
        obtain ⟨h1, h2⟩ := Belief.normal_integral (z ⬝ᵥ h.1) hs
        rw [← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normal_nonneg _ _ _), h2, ENNReal.ofReal_one]
      calc _ ≤ ∫⁻ y, (ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ENNReal.ofReal ((t + 1) / 2 * (D.E * Belief.stepP (D.Y ^ 2) z (spr h)).trace) + ENNReal.ofReal (Belief.normal (z ⬝ᵥ h.1) (Belief.spread (D.Y ^ 2) (spr h) z) y) * ∫⁻ w, bel (D.nx h z y) w * R w) := by
            refine lintegral_mono fun y => ?_
            rw [← mul_add]
            refine mul_le_mul_right ?_ _
            have h1 := ih (t + 1) (D.nx h z y) fun x => by rw [nx_spr]; exact (Gaussian.step_form_le D.v_pos (spr_pos h) x).trans (hle x)
            rw [nx_spr] at h1
            push_cast at h1 ⊢
            simpa [hR] using h1
        _ = _ := by rw [lintegral_add_left (mn.mul_const _), lintegral_mul_const _ mn, one, one_mul, stays mR]
    have e3 : ∀ w, bel h w * ∑ s ∈ range (n + 1), ENNReal.ofReal (D.due S β ((t + s : ℕ) + 1) w) = bel h w * ENNReal.ofReal (D.due S β (t + 1) w) + bel h w * R w := fun w => by
      rw [sum_range_succ', add_comm, mul_add, hR]
      have e4 : ∑ s ∈ range n, ENNReal.ofReal (D.due S β ((t + (s + 1) : ℕ) + 1) w) = ∑ s ∈ range n, ENNReal.ofReal (D.due S β ((t + 1 + s : ℕ) + 1) w) := sum_congr rfl fun s _ => by rw [show t + (s + 1) = t + 1 + s by ring]
      rw [e4, add_zero]
    simp only [e3]
    have md : Measurable fun w => bel h w * ENNReal.ofReal (D.due S β (t + 1) w) := (bel_meas h).mul (due_meas _)
    rw [lintegral_add_left md, ← add_assoc]
    have t0 : ∀ z, 0 ≤ (D.E * Belief.stepP (D.Y ^ 2) z (spr h)).trace := fun z => by rw [← D.nx_spr h z 0]; exact tr_nn _
    have sc : ∀ l, 0 ≤ D.score (t + 1) h (σ t h l) := fun l => add_nonneg (short_nn _ _) (mul_nonneg (by positivity) (lot_nonneg fun o => t0 _))
    calc _ ≤ mid fun l => ENNReal.ofReal (D.score (t + 1) h (σ t h l) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * R w := by
          refine mid_mono fun l => ?_
          rw [short_mean]
          refine (add_le_add le_rfl (mid_mono (step l))).trans ?_
          rw [mid_add, mid_const, mid_lot fun o => mul_nonneg (by positivity) (t0 _), ← add_assoc, ← ENNReal.ofReal_add (add_nonneg (short_nn _ _) (by have := tr_nn (D := D) h; positivity)) (lot_nonneg fun o => mul_nonneg (by positivity) (t0 _)), lot_mul]
          refine le_of_eq ?_
          congr 2; rw [score]; ring
      _ = ENNReal.ofReal ((lot fun l => D.score (t + 1) h (σ t h l)) + (D.E * spr h).trace / 2) + ∫⁻ w, bel h w * R w := by
          rw [mid_add, mid_const, mid_lot fun l => add_nonneg (sc l) (by have := tr_nn (D := D) h; positivity), lot_add, lot_const]
      _ ≤ _ := add_le_add ((ENNReal.ofReal_le_ofReal (add_le_add (hf t h) le_rfl)).trans (act hJ hβ0 hβ h hle t)) le_rfl

/-- **THE UPPER SIDE.** Any agent no worse than the coins by the one price loses over `N` acts, in the mean over its normal prior, no more than the worlds' own dues: in the world `w`, for act `T`, `4 Y² rough² tr(E (T (E w)(E w)ᵀ + T W + √(8T) Y E)⁻¹)`. Moves of any kind, any number of directions, no axes. -/
theorem fair_loses [Nonempty k] {h₀ : St k} (hβ : ∀ o, D.κ o ⬝ᵥ spr h₀ *ᵥ D.κ o ≤ β) (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : D.Fair σ) (N : ℕ) :
    ∫⁻ w, bel h₀ w * D.lost σ N 0 w h₀ ≤ ∫⁻ w, bel h₀ w * ∑ s ∈ range N, ENNReal.ofReal (D.due (spr h₀) β (s + 1) w) := by
  have h1 := fair_from (spr_pos h₀) hβ hσ hf N 0 h₀ fun _ => le_rfl
  simpa using h1
end Act
end Body
/-! ### What the dues come to -/

section Tools

/-- Sight of one direction through a normal chance, in the mean over the belief. -/
lemma through (h : St k) (x : k → ℝ) {s : ℝ} (hs0 : 0 < s) {g : ℝ → ℝ≥0∞} (hg : Measurable g) :
    ∫⁻ w, bel h w * ∫⁻ y, nrm s (x ⬝ᵥ w) y * g y = ∫⁻ y, ENNReal.ofReal (Belief.normal (x ⬝ᵥ h.1) (Belief.spread (s ^ 2) (spr h) x) y) * g y := by
  have hY2 : 0 < s ^ 2 := by positivity
  have m1 : Measurable fun q : (k → ℝ) × ℝ => nrm s (x ⬝ᵥ q.1) q.2 := (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal
  have mb : Measurable fun q : (k → ℝ) × ℝ => bel h q.1 * (nrm s (x ⬝ᵥ q.1) q.2 * g q.2) := ((bel_meas h).comp measurable_fst).mul (m1.mul (hg.comp measurable_snd))
  have hn : ∀ w : k → ℝ, Measurable fun y => nrm s (x ⬝ᵥ w) y * g y := fun w => (Body.nrm_meas _ _).mul hg
  calc _ = ∫⁻ w, ∫⁻ y, bel h w * (nrm s (x ⬝ᵥ w) y * g y) := lintegral_congr fun w => (lintegral_const_mul _ (hn w)).symm
    _ = ∫⁻ y, ∫⁻ w, bel h w * (nrm s (x ⬝ᵥ w) y * g y) := lintegral_lintegral_swap mb.aemeasurable
    _ = _ := lintegral_congr fun y => by
      have hP1 := Belief.stepP_posDef (φ := x) hY2 (spr_pos h)
      have e : ∀ w, bel h w * (nrm s (x ⬝ᵥ w) y * g y) = ENNReal.ofReal (Belief.normalVec (Belief.stepP (s ^ 2) x (spr h)) (h.1 + (y - x ⬝ᵥ h.1) • Belief.gain (s ^ 2) (spr h) x) w) * (ENNReal.ofReal (Belief.normal (x ⬝ᵥ h.1) (Belief.spread (s ^ 2) (spr h) x) y) * g y) := fun w => by
        rw [← mul_assoc, ← mul_assoc, bel, nrm, ← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), Belief.normal_step hY2 (spr_pos h), mul_comm (Belief.normal _ _ _), ENNReal.ofReal_mul (normalVec_nonneg _ _ _)]
      obtain ⟨h1, h2⟩ := Belief.normalVec_integral hP1 (h.1 + (y - x ⬝ᵥ h.1) • Belief.gain (s ^ 2) (spr h) x)
      simp only [e]
      rw [lintegral_mul_const _ (normalVec_cont _ _).measurable.ennreal_ofReal, ← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normalVec_nonneg _ _ _), h2, ENNReal.ofReal_one, one_mul]

lemma peak_int {A T : ℝ} (hA : 0 < A) (hT : 0 < T) : ∫⁻ y : ℝ, ENNReal.ofReal (1 / (A + T * y ^ 2)) = ENNReal.ofReal (Real.pi / √(A * T)) := by
  set c := √(T / A) with hc
  have c0 : 0 < c := Real.sqrt_pos.2 (by positivity)
  have c2 : c ^ 2 = T / A := Real.sq_sqrt (by positivity)
  have e : ∀ y : ℝ, 1 / (A + T * y ^ 2) = A⁻¹ * (1 + (c * y) ^ 2)⁻¹ := fun y => by rw [mul_pow, c2]; field_simp
  have i1 : Integrable fun y : ℝ => (1 + (c * y) ^ 2)⁻¹ := integrable_inv_one_add_sq.comp_mul_left' c0.ne'
  have i2 : ∫ y : ℝ, (1 + (c * y) ^ 2)⁻¹ = c⁻¹ * Real.pi := by
    have := Measure.integral_comp_mul_left (fun y : ℝ => (1 + y ^ 2)⁻¹) c
    rw [this, integral_univ_inv_one_add_sq, abs_of_pos (inv_pos.2 c0), smul_eq_mul]
  simp only [e]
  rw [← ofReal_integral_eq_lintegral_ofReal (i1.const_mul _) (Filter.Eventually.of_forall fun y => by positivity), integral_const_mul, i2]
  congr 1
  have : √(A * T) = A * c := by
    rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
    have : A * c * (A * c) = A ^ 2 * c ^ 2 := by ring
    rw [this, c2]; field_simp
  rw [this]; field_simp

/-- A peak, seen through a chance as wide as itself, keeps a ninth. -/
lemma peak_seen {A T : ℝ} (hA : 0 < A) (hT : 0 < T) (t : ℝ) : ENNReal.ofReal (1 / (A + T * t ^ 2)) ≤ ENNReal.ofReal 9 * ∫⁻ y, nrm (√(A / T)) t y * ENNReal.ofReal (1 / (A + T * y ^ 2)) := by
  set s := √(A / T) with hs
  have s0 : 0 < s := Real.sqrt_pos.2 (by positivity)
  have s2 : s ^ 2 = A / T := Real.sq_sqrt (by positivity)
  have hπ := Real.pi_lt_d2
  have low : ∀ y ∈ Set.Icc (t - s) (t + s), ENNReal.ofReal (1 / (18 * s) * (1 / (A + T * t ^ 2))) ≤ nrm s t y * ENNReal.ofReal (1 / (A + T * y ^ 2)) := fun y hy => by
    have h1 : (y - t) ^ 2 ≤ s ^ 2 := sq_le_sq' (by linarith [hy.1]) (by linarith [hy.2])
    have h2 : A + T * y ^ 2 ≤ 3 * (A + T * t ^ 2) := by
      have h3 : y ^ 2 ≤ 2 * t ^ 2 + 2 * s ^ 2 := by nlinarith [sq_nonneg (y - 2 * t)]
      have h4 : T * y ^ 2 ≤ T * (2 * t ^ 2 + 2 * s ^ 2) := mul_le_mul_of_nonneg_left h3 hT.le
      have h5 : T * s ^ 2 = A := by rw [s2]; field_simp
      nlinarith [sq_nonneg t, mul_nonneg hT.le (sq_nonneg t)]
    have h3 : 1 / (6 * s) ≤ Belief.normal t (s ^ 2) y := by
      have e1 : √(2 * Real.pi * s ^ 2) ≤ 3 * s := Real.sqrt_le_iff.2 ⟨by positivity, by nlinarith [sq_nonneg s]⟩
      have e2 : (1 : ℝ) / 2 ≤ Real.exp (-((s ^ 2)⁻¹ * (y - t) ^ 2) / 2) := by
        have : (s ^ 2)⁻¹ * (y - t) ^ 2 ≤ 1 := by rw [inv_mul_le_iff₀ (by positivity)]; linarith
        have := Real.add_one_le_exp (-((s ^ 2)⁻¹ * (y - t) ^ 2) / 2)
        linarith
      have e3 : (3 * s)⁻¹ ≤ (√(2 * Real.pi * s ^ 2))⁻¹ := inv_anti₀ (by positivity) e1
      calc 1 / (6 * s) = (3 * s)⁻¹ * (1 / 2) := by field_simp; norm_num
        _ ≤ _ := mul_le_mul e3 e2 (by norm_num) (by positivity)
    have h4 : 1 / (3 * (A + T * t ^ 2)) ≤ 1 / (A + T * y ^ 2) := one_div_le_one_div_of_le (by positivity) h2
    rw [nrm, ← ENNReal.ofReal_mul (normal_nonneg _ _ _)]
    refine ENNReal.ofReal_le_ofReal ?_
    calc _ = 1 / (6 * s) * (1 / (3 * (A + T * t ^ 2))) := by field_simp; norm_num
      _ ≤ _ := mul_le_mul h3 h4 (by positivity) (normal_nonneg _ _ _)
  calc _ = ENNReal.ofReal 9 * (ENNReal.ofReal (1 / (18 * s) * (1 / (A + T * t ^ 2))) * volume (Set.Icc (t - s) (t + s))) := by
        rw [Real.volume_Icc, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by norm_num)]
        congr 1; field_simp; ring
    _ = ENNReal.ofReal 9 * ∫⁻ _ in Set.Icc (t - s) (t + s), ENNReal.ofReal (1 / (18 * s) * (1 / (A + T * t ^ 2))) := by rw [setLIntegral_const]
    _ ≤ _ := mul_le_mul_right ((setLIntegral_mono' measurableSet_Icc low).trans (setLIntegral_le_lintegral _ _)) _

/-- **A peak in one direction, in the mean over the belief**: its own width beside the spread there. -/
lemma peak_mean (h : St k) (x : k → ℝ) (hx : 0 < x ⬝ᵥ spr h *ᵥ x) {A T : ℝ} (hA : 0 < A) (hT : 0 < T) :
    ∫⁻ w, bel h w * ENNReal.ofReal (1 / (A + T * (x ⬝ᵥ w) ^ 2)) ≤ ENNReal.ofReal (12 / (√(x ⬝ᵥ spr h *ᵥ x) * √(A * T))) := by
  have s0 : 0 < √(A / T) := Real.sqrt_pos.2 (by positivity)
  set σ := √(x ⬝ᵥ spr h *ᵥ x) with hσ
  have σ0 : 0 < σ := Real.sqrt_pos.2 hx
  have mg : Measurable fun y : ℝ => ENNReal.ofReal (1 / (A + T * y ^ 2)) := by
    simp only [one_div]
    exact (((measurable_id.pow_const 2).const_mul T).const_add A).inv.ennreal_ofReal
  have m1 : Measurable fun w : k → ℝ => bel h w * ∫⁻ y, nrm √(A / T) (x ⬝ᵥ w) y * ENNReal.ofReal (1 / (A + T * y ^ 2)) := by
    refine (bel_meas h).mul (Measurable.lintegral_prod_right' (f := fun q : (k → ℝ) × ℝ => nrm √(A / T) (x ⬝ᵥ q.1) q.2 * ENNReal.ofReal (1 / (A + T * q.2 ^ 2))) ?_)
    exact (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal.mul (mg.comp measurable_snd)
  have top : ∀ y, Belief.normal (x ⬝ᵥ h.1) (Belief.spread (√(A / T) ^ 2) (spr h) x) y ≤ (5 / 2 * σ)⁻¹ := fun y => by
    have h1 : σ ^ 2 ≤ Belief.spread (√(A / T) ^ 2) (spr h) x := by
      rw [hσ, Real.sq_sqrt hx.le, Belief.spread]; linarith [sq_nonneg √(A / T)]
    have hsp : 0 < Belief.spread (√(A / T) ^ 2) (spr h) x := lt_of_lt_of_le (by positivity) h1
    have h2 : 5 / 2 * σ ≤ √(2 * Real.pi * Belief.spread (√(A / T) ^ 2) (spr h) x) := by
      refine Real.le_sqrt_of_sq_le ?_
      nlinarith [Real.pi_gt_d2]
    have h3 : Real.exp (-((Belief.spread (√(A / T) ^ 2) (spr h) x)⁻¹ * (y - x ⬝ᵥ h.1) ^ 2) / 2) ≤ 1 := Real.exp_le_one_iff.2 (by have : 0 ≤ (Belief.spread (√(A / T) ^ 2) (spr h) x)⁻¹ * (y - x ⬝ᵥ h.1) ^ 2 := by positivity
                                                                                                                                 linarith)
    exact (mul_le_of_le_one_right (by positivity) h3).trans (inv_anti₀ (by positivity) h2)
  calc _ ≤ ∫⁻ w, ENNReal.ofReal 9 * (bel h w * ∫⁻ y, nrm √(A / T) (x ⬝ᵥ w) y * ENNReal.ofReal (1 / (A + T * y ^ 2))) := lintegral_mono fun w => by
        rw [mul_left_comm]; exact mul_le_mul_right (peak_seen hA hT _) _
    _ = ENNReal.ofReal 9 * ∫⁻ y, ENNReal.ofReal (Belief.normal (x ⬝ᵥ h.1) (Belief.spread (√(A / T) ^ 2) (spr h) x) y) * ENNReal.ofReal (1 / (A + T * y ^ 2)) := by rw [lintegral_const_mul _ m1, through h x s0 mg]
    _ ≤ ENNReal.ofReal 9 * ∫⁻ y, ENNReal.ofReal (5 / 2 * σ)⁻¹ * ENNReal.ofReal (1 / (A + T * y ^ 2)) := mul_le_mul_right (lintegral_mono fun y => mul_le_mul_left (ENNReal.ofReal_le_ofReal (top y)) _) _
    _ = ENNReal.ofReal (9 * ((5 / 2 * σ)⁻¹ * (Real.pi / √(A * T)))) := by rw [lintegral_const_mul _ mg, peak_int hA hT, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by norm_num)]
    _ ≤ _ := by
      refine ENNReal.ofReal_le_ofReal ?_
      have h1 : 0 < √(A * T) := Real.sqrt_pos.2 (by positivity)
      rw [show 9 * ((5 / 2 * σ)⁻¹ * (Real.pi / √(A * T))) = (18 / 5 * Real.pi) / (σ * √(A * T)) by field_simp; norm_num]
      exact div_le_div_of_nonneg_right (by linarith [Real.pi_lt_d2]) (by positivity)

/-- A direction squared is no more than what is unknown along it times how far out the world lies. -/
lemma far (h : St k) (x w : k → ℝ) : (x ⬝ᵥ w) ^ 2 ≤ (x ⬝ᵥ spr h *ᵥ x) * (w ⬝ᵥ (spr h)⁻¹ *ᵥ w) := by
  have hS := spr_pos h
  set q := w ⬝ᵥ (spr h)⁻¹ *ᵥ w with hq
  have q0 : 0 ≤ q := form_nonneg hS.inv w
  have h1 : ∀ s : ℝ, 0 ≤ q - 2 * s * (x ⬝ᵥ w) + s ^ 2 * (x ⬝ᵥ spr h *ᵥ x) := fun s => by
    have h2 := form_nonneg hS.inv (w - s • (spr h *ᵥ x))
    rw [mulVec_sub, mulVec_smul, (undo hS x).1, dotProduct_sub, sub_dotProduct, sub_dotProduct, ← hq, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, symm_form hS.inv w (spr h *ᵥ x), (undo hS x).1, dotProduct_comm w x, dotProduct_comm (spr h *ᵥ x) x] at h2
    simp only [smul_eq_mul] at h2; linarith
  set a := x ⬝ᵥ spr h *ᵥ x with ha
  have a0 : 0 ≤ a := form_nonneg hS x
  have h3 := discrim_le_zero (a := a) (b := -(2 * (x ⬝ᵥ w))) (c := q) fun s => by nlinarith [h1 s]
  rw [discrim] at h3; nlinarith

/-- A form is no less than its lower bound by the axes, and its inverse no more. -/
lemma diag_bound {K E : Matrix k k ℝ} (hK : K.PosDef) {g : k → k → ℝ} (hE : ∀ C : Matrix k k ℝ, (E * C).trace = ∑ i, g i ⬝ᵥ C *ᵥ g i) {d : k → ℝ} (hd : ∀ j, 0 < d j) (h : ∀ x : k → ℝ, ∑ j, d j * x j ^ 2 ≤ x ⬝ᵥ K *ᵥ x) :
    (E * K⁻¹).trace ≤ ∑ j, E j j / d j := by
  have h1 : ∀ i, g i ⬝ᵥ K⁻¹ *ᵥ g i ≤ ∑ j, g i j ^ 2 / d j := fun i => by
    set x := K⁻¹ *ᵥ g i with hx
    have e1 : x ⬝ᵥ K *ᵥ x = g i ⬝ᵥ x := by rw [hx, (undo hK (g i)).2, dotProduct_comm]
    have h2 := h x
    have h3 : ∑ j, (2 * (g i j * x j) - d j * x j ^ 2) ≤ ∑ j, g i j ^ 2 / d j := sum_le_sum fun j _ => by
      rw [le_div_iff₀ (hd j)]; nlinarith [sq_nonneg (g i j - d j * x j)]
    rw [sum_sub_distrib, ← mul_sum] at h3
    change 2 * (g i ⬝ᵥ x) - _ ≤ _ at h3
    linarith
  have h2 : ∀ j, E j j = ∑ i, g i j ^ 2 := fun j => by
    have e : (E * single j j 1).trace = E j j := by simp [trace_mul_single]
    rw [← e, hE]
    refine sum_congr rfl fun i _ => ?_
    rw [single_mulVec]; simp [sq, dotProduct, Function.update_apply]
  rw [hE]
  refine (sum_le_sum fun i _ => h1 i).trans (le_of_eq ?_)
  rw [sum_comm]
  exact sum_congr rfl fun j _ => by rw [h2, sum_div]

lemma sum_inv (N : ℕ) : ∑ s ∈ range N, 1 / ((s : ℝ) + 1) ≤ 1 + Real.log N := by
  induction N with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    · have n0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
      have h := Real.one_sub_inv_le_log_of_pos (by positivity : (0 : ℝ) < (n + 1) / n)
      rw [Real.log_div (by positivity) n0.ne'] at h
      have e : 1 - (((n : ℝ) + 1) / n)⁻¹ = 1 / (n + 1) := by field_simp; ring
      push_cast; linarith

lemma sum_root (N : ℕ) : ∑ s ∈ range N, 1 / √((s : ℝ) + 1) ≤ 2 * √N := by
  induction N with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ]
    set a := √((n : ℝ) + 1) with ha
    set b := √(n : ℝ) with hb
    have a0 : 0 < a := Real.sqrt_pos.2 (by positivity)
    have a2 : a ^ 2 = n + 1 := Real.sq_sqrt (by positivity)
    have b2 : b ^ 2 = n := Real.sq_sqrt (by positivity)
    have : 1 / a ≤ 2 * a - 2 * b := by rw [div_le_iff₀ a0]; nlinarith [sq_nonneg (a - b)]
    push_cast; rw [← ha]; linarith

lemma sum_quarter (N : ℕ) : ∑ s ∈ range N, 1 / √√((s : ℝ) + 1) ^ 3 ≤ 4 * √√N := by
  induction N with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ]
    set a := √√((n : ℝ) + 1) with ha
    set b := √√(n : ℝ) with hb
    have a0 : 0 < a := Real.sqrt_pos.2 (Real.sqrt_pos.2 (by positivity))
    have b0 : 0 ≤ b := Real.sqrt_nonneg _
    have a4 : a ^ 4 = n + 1 := by rw [show a ^ 4 = (a ^ 2) ^ 2 by ring, ha, Real.sq_sqrt (Real.sqrt_nonneg _), Real.sq_sqrt (by positivity)]
    have b4 : b ^ 4 = n := by rw [show b ^ 4 = (b ^ 2) ^ 2 by ring, hb, Real.sq_sqrt (Real.sqrt_nonneg _), Real.sq_sqrt (by positivity)]
    have hab : b ≤ a := Real.sqrt_le_sqrt (Real.sqrt_le_sqrt (by linarith))
    have : 1 / a ^ 3 ≤ 4 * a - 4 * b := by
      rw [div_le_iff₀ (by positivity)]
      have h1 : (a - b) * (a ^ 3 + a ^ 2 * b + a * b ^ 2 + b ^ 3) = 1 := by linear_combination a4 - b4
      have h2 : a ^ 3 + a ^ 2 * b + a * b ^ 2 + b ^ 3 ≤ 4 * a ^ 3 := by
        have := pow_le_pow_left₀ b0 hab 2
        have := pow_le_pow_left₀ b0 hab 3
        nlinarith [mul_le_mul_of_nonneg_left hab (sq_nonneg a), mul_le_mul_of_nonneg_left (pow_le_pow_left₀ b0 hab 2) a0.le]
      nlinarith [mul_le_mul_of_nonneg_left h2 (sub_nonneg.2 hab)]
    push_cast; rw [← ha]; linarith
end Tools
section Comes

/-- The same record with a prior a little wider, by `1 + 1 / d` in the spread. -/
noncomputable def wide [Nonempty k] (h : St k) : St k := (0, ⟨√(1 + 1 / Fintype.card k) • h.2.1, by
  rw [det_smul]; exact mul_ne_zero (pow_ne_zero _ (Real.sqrt_pos.2 (by positivity)).ne') h.2.2⟩)

lemma wide_spr [Nonempty k] (h : St k) : spr (wide h) = (1 + 1 / (Fintype.card k : ℝ)) • spr h := by
  rw [spr, wide, spr]
  simp only [transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
  rw [Real.mul_self_sqrt (by positivity)]

/-- What grows slower than the prior falls is paid for by a factor 2 and the wider prior. -/
lemma wide_bel [Nonempty k] (h : St k) (h0 : h.1 = 0) (w : k → ℝ) : bel h w * ENNReal.ofReal (Real.exp ((w ⬝ᵥ (spr h)⁻¹ *ᵥ w) / (2 * (Fintype.card k + 1)))) ≤ ENNReal.ofReal 2 * bel (wide h) w := by
  have d0 : (0 : ℝ) < Fintype.card k := by exact_mod_cast Fintype.card_pos
  set d := (Fintype.card k : ℝ) with hd
  set q := w ⬝ᵥ (spr h)⁻¹ *ᵥ w with hq
  have hS := spr_pos h
  have r0 : 0 < 1 + 1 / d := by positivity
  have hdet : (spr (wide h)).det = (1 + 1 / d) ^ Fintype.card k * (spr h).det := by rw [wide_spr, det_smul]
  have hinv : (spr (wide h))⁻¹ = (1 + 1 / d)⁻¹ • (spr h)⁻¹ := by
    rw [wide_spr]
    refine inv_eq_left_inv ?_
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, nonsing_inv_mul _ hS.det_pos.ne'.isUnit, inv_mul_cancel₀ r0.ne', one_smul]
  have hp : (1 + 1 / d) ^ Fintype.card k ≤ 4 := by
    have h1 : 1 + 1 / d ≤ Real.exp (1 / d) := by linarith [Real.add_one_le_exp (1 / d)]
    have h2 := pow_le_pow_left₀ r0.le h1 (Fintype.card k)
    rw [← Real.exp_natCast_mul, ← hd, mul_one_div_cancel d0.ne'] at h2
    have h3 : (1 : ℝ) / 2 ≤ Real.exp (-(1 / 2)) := by linarith [Real.add_one_le_exp (-(1 / 2 : ℝ))]
    have h4 : Real.exp 1 * (Real.exp (-(1 / 2)) * Real.exp (-(1 / 2))) = 1 := by rw [← Real.exp_add, ← Real.exp_add]; norm_num
    nlinarith [Real.exp_pos 1, mul_le_mul h3 h3 (by norm_num) (Real.exp_nonneg _)]
  have hsq : √((1 + 1 / d) ^ Fintype.card k) ≤ 2 := Real.sqrt_le_iff.2 ⟨by norm_num, by linarith⟩
  have p0 : 0 < √((1 + 1 / d) ^ Fintype.card k) := Real.sqrt_pos.2 (by positivity)
  have hD : 0 < √(spr h).det := Real.sqrt_pos.2 hS.det_pos
  have c0 : 0 < √(2 * Real.pi) ^ Fintype.card k := pow_pos (Real.sqrt_pos.2 (by positivity)) _
  simp only [bel]
  rw [← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), ← ENNReal.ofReal_mul (by norm_num)]
  refine ENNReal.ofReal_le_ofReal ?_
  unfold Belief.normalVec Belief.energy
  rw [h0, hinv, hdet, show (wide h).1 = 0 from rfl, sub_zero, smul_mulVec, dotProduct_smul, ← hq, smul_eq_mul, mul_assoc, ← Real.exp_add, Real.sqrt_mul (show 0 ≤ (1 + 1 / d) ^ Fintype.card k by positivity)]
  have e1 : -q / 2 + q / (2 * (d + 1)) = -((1 + 1 / d)⁻¹ * q) / 2 := by field_simp; ring
  rw [e1, ← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ (Real.exp_nonneg _)
  rw [show (√(2 * Real.pi) ^ Fintype.card k * √(spr h).det)⁻¹ = √((1 + 1 / d) ^ Fintype.card k) * (√(2 * Real.pi) ^ Fintype.card k * (√((1 + 1 / d) ^ Fintype.card k) * √(spr h).det))⁻¹ by field_simp]
  exact mul_le_mul_of_nonneg_right hsq (by positivity)

lemma line_exp {p r q n : ℝ} (hp : 0 ≤ p) (hr : 0 ≤ r) (hq : 0 ≤ q) (hn : 0 < n) : p + r * q ≤ (p + n * r) * Real.exp (q / n) := by
  have h1 : 1 + q / n ≤ Real.exp (q / n) := by linarith [Real.add_one_le_exp (q / n)]
  have h2 : 0 ≤ q / n := by positivity
  calc p + r * q = p + n * r * (q / n) := by field_simp
    _ ≤ (p + n * r) * (1 + q / n) := by nlinarith [mul_nonneg hp h2, mul_nonneg hn.le hr]
    _ ≤ _ := mul_le_mul_of_nonneg_left h1 (by positivity)

namespace Body
variable {D : Body k O} {β : ℝ}

/-- How far the best place lies out, by a form. -/
lemma out (h : St k) {S : Matrix k k ℝ} (hS : S.PosDef) (w : k → ℝ) : (D.E *ᵥ w) ⬝ᵥ S *ᵥ (D.E *ᵥ w) ≤ (D.E * S * D.E * spr h).trace * (w ⬝ᵥ (spr h)⁻¹ *ᵥ w) := by
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor hS
  have e1 : (D.E * S * D.E * spr h).trace = ∑ i, (J * D.E) i ⬝ᵥ spr h *ᵥ (J * D.E) i := by
    rw [← tr_form, transpose_mul, E_symm, hJ]; simp only [Matrix.mul_assoc]
  rw [e1, sum_mul, hJ, root_form]
  refine sum_le_sum fun i _ => ?_
  have h2 : J i ⬝ᵥ D.E *ᵥ w = (J * D.E) i ⬝ᵥ w := D.row_mul J w i
  rw [h2]; exact far h _ _

/-- The factor for the chance in the pay, once for all. `n` shares it out. -/
noncomputable def much (D : Body k O) (β n : ℝ) (h : St k) : ℝ := (1 + 3 * β / D.Y ^ 2) + n * (3 * Fintype.card k * (D.E * spr h * D.E * spr h).trace / D.Y ^ 2)

lemma out_nn (h : St k) {S : Matrix k k ℝ} (hS : S.PosDef) : 0 ≤ (D.E * S * D.E * spr h).trace := by
  obtain ⟨J, _, hJ⟩ := Belief.exists_factor hS
  have e1 : (D.E * S * D.E * spr h).trace = ∑ i, (J * D.E) i ⬝ᵥ spr h *ᵥ (J * D.E) i := by
    rw [← tr_form, transpose_mul, E_symm, hJ]; simp only [Matrix.mul_assoc]
  rw [e1]; exact sum_nonneg fun i _ => form_nonneg (spr_pos h) _

lemma rough_nn (hβ : 0 ≤ β) (h : St k) (w : k → ℝ) : 0 ≤ D.rough (spr h) β w := by
  have := form_nonneg (spr_pos h) (D.E *ᵥ w); unfold rough; positivity

lemma rough_le (hβ : 0 ≤ β) (h : St k) {n : ℝ} (hn : 0 < n) (w : k → ℝ) : D.rough (spr h) β w ^ 2 ≤ D.much β n h ^ 2 * Real.exp (2 * ((w ⬝ᵥ (spr h)⁻¹ *ᵥ w) / n)) := by
  have q0 := form_nonneg (spr_pos h).inv w
  have hY := D.hY
  have h1 := out (D := D) h (spr_pos h) w
  have h2 := line_exp (p := 1 + 3 * β / D.Y ^ 2) (r := 3 * Fintype.card k * (D.E * spr h * D.E * spr h).trace / D.Y ^ 2) (by positivity) (by have := out_nn (D := D) h (spr_pos h); positivity) q0 hn
  have h3 : D.rough (spr h) β w ≤ (1 + 3 * β / D.Y ^ 2) + 3 * Fintype.card k * (D.E * spr h * D.E * spr h).trace / D.Y ^ 2 * (w ⬝ᵥ (spr h)⁻¹ *ᵥ w) := by
    have h4 := mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ 3 * Fintype.card k / D.Y ^ 2)
    unfold rough
    calc _ = (1 + 3 * β / D.Y ^ 2) + 3 * Fintype.card k / D.Y ^ 2 * ((D.E *ᵥ w) ⬝ᵥ spr h *ᵥ (D.E *ᵥ w)) := by ring
      _ ≤ (1 + 3 * β / D.Y ^ 2) + 3 * Fintype.card k / D.Y ^ 2 * ((D.E * spr h * D.E * spr h).trace * (w ⬝ᵥ (spr h)⁻¹ *ᵥ w)) := by linarith
      _ = _ := by ring
  calc _ ≤ (D.much β n h * Real.exp ((w ⬝ᵥ (spr h)⁻¹ *ᵥ w) / n)) ^ 2 := pow_le_pow_left₀ (rough_nn hβ h w) (h3.trans h2) 2
    _ = _ := by rw [mul_pow, ← Real.exp_natCast_mul]; norm_num

/-- What a lone act may cost, from a form below `seen` by the axes. -/
lemma due_le {S : Matrix k k ℝ} {T : ℝ} (hT : 0 < T) (w : k → ℝ) {d : k → ℝ} (hd : ∀ j, 0 < d j) (h : ∀ x : k → ℝ, ∑ j, d j * x j ^ 2 ≤ x ⬝ᵥ D.seen T w *ᵥ x) :
    D.due S β T w ≤ 4 * D.Y ^ 2 * D.rough S β w ^ 2 * ∑ j, D.E j j / d j := by
  obtain ⟨g, hg⟩ := D.rows
  exact mul_le_mul_of_nonneg_left (diag_bound (D.seen_pos hT w) hg hd h) (by have := D.hY; positivity)

lemma E_nn (j : k) : 0 ≤ D.E j j := diag_nn D.E_pos j

lemma root_eight : 8 / 3 ≤ √(8 : ℝ) := Real.le_sqrt_of_sq_le (by norm_num)

variable [Nonempty k] {h₀ : St k}

/-- Dues that fall like `1 / T` and `1 / √T`, summed and in the mean over the prior. -/
lemma dues_sum (hμ : h₀.1 = 0) (hβ : 0 ≤ β) {p r : ℝ} (hp : 0 ≤ p) (hr : 0 ≤ r)
    (one : ∀ (s : ℕ) w, D.due (spr h₀) β (s + 1) w ≤ D.rough (spr h₀) β w ^ 2 * (p * (1 / ((s : ℝ) + 1)) + r * (1 / √((s : ℝ) + 1)))) (N : ℕ) :
    ∫⁻ w, bel h₀ w * ∑ s ∈ range N, ENNReal.ofReal (D.due (spr h₀) β (s + 1) w) ≤ ENNReal.ofReal (2 * D.much β (4 * (Fintype.card k + 1)) h₀ ^ 2 * (p * (1 + Real.log N) + 2 * r * √N)) := by
  set M := D.much β (4 * (Fintype.card k + 1)) h₀ with hM
  have logn : 0 ≤ Real.log N := Real.log_natCast_nonneg N
  set Z := p * (1 + Real.log N) + 2 * r * √N with hZ
  have Z0 : 0 ≤ Z := by positivity
  have all : ∀ w, ∑ s ∈ range N, ENNReal.ofReal (D.due (spr h₀) β (s + 1) w) ≤ ENNReal.ofReal (M ^ 2 * Z) * ENNReal.ofReal (Real.exp ((w ⬝ᵥ (spr h₀)⁻¹ *ᵥ w) / (2 * (Fintype.card k + 1)))) := fun w => by
    have r0 := sq_nonneg (D.rough (spr h₀) β w)
    calc _ ≤ ∑ s ∈ range N, ENNReal.ofReal (D.rough (spr h₀) β w ^ 2 * (p * (1 / ((s : ℝ) + 1)) + r * (1 / √((s : ℝ) + 1)))) := sum_le_sum fun s _ => ENNReal.ofReal_le_ofReal (one s w)
      _ = ENNReal.ofReal (D.rough (spr h₀) β w ^ 2 * (p * ∑ s ∈ range N, 1 / ((s : ℝ) + 1) + r * ∑ s ∈ range N, 1 / √((s : ℝ) + 1))) := by
        rw [← ENNReal.ofReal_sum_of_nonneg fun s _ => by positivity, ← mul_sum, sum_add_distrib, ← mul_sum, ← mul_sum]
      _ ≤ ENNReal.ofReal (D.rough (spr h₀) β w ^ 2 * Z) := ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (by
          have h1 := mul_le_mul_of_nonneg_left (sum_inv N) (by positivity : 0 ≤ p)
          have h2 := mul_le_mul_of_nonneg_left (sum_root N) (by positivity : 0 ≤ r)
          rw [hZ]; linarith) r0)
      _ ≤ _ := by
        rw [← ENNReal.ofReal_mul (by positivity)]
        refine ENNReal.ofReal_le_ofReal ?_
        have h1 := mul_le_mul_of_nonneg_right (rough_le (D := D) hβ h₀ (by positivity : (0 : ℝ) < 4 * (Fintype.card k + 1)) w) Z0
        rw [show 2 * ((w ⬝ᵥ (spr h₀)⁻¹ *ᵥ w) / (4 * ((Fintype.card k : ℝ) + 1))) = (w ⬝ᵥ (spr h₀)⁻¹ *ᵥ w) / (2 * (Fintype.card k + 1)) by field_simp; ring] at h1
        linarith
  calc _ ≤ ∫⁻ w, ENNReal.ofReal (M ^ 2 * Z) * (ENNReal.ofReal 2 * bel (wide h₀) w) := lintegral_mono fun w => by
        refine (mul_le_mul_right (all w) _).trans ?_
        rw [mul_left_comm]; exact mul_le_mul_right (wide_bel h₀ hμ w) _
    _ = _ := by
        rw [lintegral_const_mul _ ((bel_meas _).const_mul _), lintegral_const_mul _ (bel_meas _), bel_one, mul_one, ← ENNReal.ofReal_mul (by positivity)]
        congr 1; ring
/-- **Nothing kicked, nothing told by the place itself**: `3 Y √N` for each direction, whatever the shape of `Q`. -/
theorem dues_root (hμ : h₀.1 = 0) (hβ : 0 ≤ β) (N : ℕ) :
    ∫⁻ w, bel h₀ w * ∑ s ∈ range N, ENNReal.ofReal (D.due (spr h₀) β (s + 1) w) ≤ ENNReal.ofReal (2 * D.much β (4 * (Fintype.card k + 1)) h₀ ^ 2 * (3 * D.Y * Fintype.card k * √N)) := by
  have hY := D.hY
  refine (dues_sum hμ hβ le_rfl (by positivity : 0 ≤ 3 / 2 * D.Y * Fintype.card k) (fun s w => ?_) N).trans (le_of_eq (by congr 1; ring))
  have hT : (0 : ℝ) < s + 1 := by positivity
  have hr : 0 < √((s : ℝ) + 1) := Real.sqrt_pos.2 hT
  obtain ⟨g, hg⟩ := D.rows
  set κ := √(8 * ((s : ℝ) + 1)) * D.Y with hκ
  have k0 : 0 < κ := by positivity
  have h1 : (D.E * (D.seen (s + 1) w)⁻¹).trace ≤ κ⁻¹ * Fintype.card k := by
    have h2 : (D.E * D.E⁻¹).trace = Fintype.card k := by rw [mul_nonsing_inv _ D.E_pos.det_pos.ne'.isUnit, trace_one]
    rw [← h2, hg, hg, mul_sum]
    refine sum_le_sum fun i _ => ?_
    set x := (D.seen (s + 1) w)⁻¹ *ᵥ g i with hx
    have h3 : x ⬝ᵥ D.seen (s + 1) w *ᵥ x = g i ⬝ᵥ x := by rw [hx, (undo (D.seen_pos hT w) (g i)).2, dotProduct_comm]
    have h4 := upto_mul D.E_pos (g i) x k0
    have h5 : κ * (x ⬝ᵥ D.E *ᵥ x) ≤ x ⬝ᵥ D.seen (s + 1) w *ᵥ x := by
      rw [seen_form]
      have : 0 ≤ x ⬝ᵥ D.W *ᵥ x := by rw [W_form]; exact lot_nonneg fun _ => sq_nonneg _
      have := sq_nonneg (x ⬝ᵥ D.E *ᵥ w)
      exact le_add_of_nonneg_left (by positivity)
    linarith
  have e3 : κ⁻¹ ≤ 3 / 8 * (1 / √((s : ℝ) + 1)) / D.Y := by
    rw [hκ, Real.sqrt_mul (by norm_num), show 3 / 8 * (1 / √((s : ℝ) + 1)) / D.Y = (8 / 3 * √((s : ℝ) + 1) * D.Y)⁻¹ by field_simp]
    exact inv_anti₀ (by positivity) (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right root_eight hr.le) hY.le)
  calc _ = D.rough (spr h₀) β w ^ 2 * (4 * D.Y ^ 2 * (D.E * (D.seen (s + 1) w)⁻¹).trace) := by rw [due]; ring
    _ ≤ D.rough (spr h₀) β w ^ 2 * (4 * D.Y ^ 2 * (3 / 8 * (1 / √((s : ℝ) + 1)) / D.Y * Fintype.card k)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_right e3 (Nat.cast_nonneg _))) (by positivity)) (sq_nonneg _)
    _ = _ := by field_simp; ring

/-- **A log for what kicks reach, `√N` for what they don't**, in the mean over a normal prior round nought. `A`: the directions kicked, `c` how hard; `l` bounds `E = Q⁻¹` from below. How many are kicked is only in the log. -/
theorem dues_apart (hμ : h₀.1 = 0) (hβ : 0 ≤ β) {A : Finset k} {c l : k → ℝ} (hc : ∀ j ∈ A, 0 < c j) (hW : ∀ x : k → ℝ, ∑ j ∈ A, c j * x j ^ 2 ≤ x ⬝ᵥ D.W *ᵥ x) (hl : ∀ j, 0 < l j) (hE : ∀ x : k → ℝ, ∑ j, l j * x j ^ 2 ≤ x ⬝ᵥ D.E *ᵥ x) (N : ℕ) :
    ∫⁻ w, bel h₀ w * ∑ s ∈ range N, ENNReal.ofReal (D.due (spr h₀) β (s + 1) w) ≤
      ENNReal.ofReal (2 * D.much β (4 * (Fintype.card k + 1)) h₀ ^ 2 * (4 * D.Y ^ 2 * (1 + Real.log N) * ∑ j ∈ A, D.E j j / c j + 3 * D.Y * √N * ∑ j ∈ Aᶜ, D.E j j / l j)) := by
  have hY := D.hY
  set M := D.much β (4 * (Fintype.card k + 1)) h₀ with hM
  set a := ∑ j ∈ A, D.E j j / c j with ha
  set b := ∑ j ∈ Aᶜ, D.E j j / l j with hb
  have a0 : 0 ≤ a := sum_nonneg fun j hj => div_nonneg (E_nn j) (hc j hj).le
  have b0 : 0 ≤ b := sum_nonneg fun j _ => div_nonneg (E_nn j) (hl j).le
  have logn : 0 ≤ Real.log N := Real.log_natCast_nonneg N
  set Z := 4 * D.Y ^ 2 * (1 + Real.log N) * a + 3 * D.Y * √N * b with hZ
  have Z0 : 0 ≤ Z := by positivity
  have one : ∀ (s : ℕ) w, D.due (spr h₀) β (s + 1) w ≤ D.rough (spr h₀) β w ^ 2 * (4 * D.Y ^ 2 * a * (1 / ((s : ℝ) + 1)) + 3 / 2 * D.Y * b * (1 / √((s : ℝ) + 1))) := fun s w => by
    have hT : (0 : ℝ) < s + 1 := by positivity
    have hr : 0 < √((s : ℝ) + 1) := Real.sqrt_pos.2 hT
    set d : k → ℝ := fun j => if j ∈ A then (s + 1) * c j else √(8 * (s + 1)) * D.Y * l j with hd
    have d0 : ∀ j, 0 < d j := fun j => by
      by_cases hj : j ∈ A
      · simp only [hd, hj, ite_true]; have := hc j hj; positivity
      · simp only [hd, hj, ite_false]; have := hl j; positivity
    have h1 : ∀ x : k → ℝ, ∑ j, d j * x j ^ 2 ≤ x ⬝ᵥ D.seen (s + 1) w *ᵥ x := fun x => by
      rw [seen_form]
      have e1 : ∑ j, d j * x j ^ 2 = (s + 1) * ∑ j ∈ A, c j * x j ^ 2 + √(8 * (s + 1)) * D.Y * ∑ j ∈ Aᶜ, l j * x j ^ 2 := by
        rw [← sum_add_sum_compl A, mul_sum, mul_sum]
        refine congrArg₂ _ (sum_congr rfl fun j hj => ?_) (sum_congr rfl fun j hj => ?_)
        · simp only [hd, hj, ite_true]; ring
        · simp only [hd, mem_compl.1 hj, ite_false]; ring
      have e2 : ∑ j ∈ Aᶜ, l j * x j ^ 2 ≤ x ⬝ᵥ D.E *ᵥ x := (sum_le_sum_of_subset_of_nonneg (subset_univ _) fun j _ _ => mul_nonneg (hl j).le (sq_nonneg _)).trans (hE x)
      rw [e1]
      have e3 := mul_le_mul_of_nonneg_left (hW x) hT.le
      have e4 := mul_le_mul_of_nonneg_left e2 (by positivity : 0 ≤ √(8 * ((s : ℝ) + 1)) * D.Y)
      have e5 := mul_nonneg hT.le (sq_nonneg (x ⬝ᵥ D.E *ᵥ w))
      linarith
    refine (due_le hT w d0 h1).trans ?_
    rw [← sum_add_sum_compl A]
    have e1 : ∑ j ∈ A, D.E j j / d j = a * (1 / ((s : ℝ) + 1)) := by
      rw [ha, sum_mul]; refine sum_congr rfl fun j hj => ?_
      simp only [hd, hj, ite_true]; have := (hc j hj).ne'; field_simp
    have e2 : ∑ j ∈ Aᶜ, D.E j j / d j = b * (1 / √(8 * (s + 1)) / D.Y) := by
      rw [hb, sum_mul]; refine sum_congr rfl fun j hj => ?_
      simp only [hd, mem_compl.1 hj, ite_false]; have := (hl j).ne'; field_simp
    rw [e1, e2]
    have e3 : 1 / √(8 * ((s : ℝ) + 1)) ≤ 3 / 8 * (1 / √((s : ℝ) + 1)) := by
      rw [Real.sqrt_mul (by norm_num), show 3 / 8 * (1 / √((s : ℝ) + 1)) = 1 / (8 / 3 * √((s : ℝ) + 1)) by field_simp]
      exact one_div_le_one_div_of_le (by positivity) (mul_le_mul_of_nonneg_right root_eight hr.le)
    have e4 : 4 * D.Y ^ 2 * (b * (1 / √(8 * ((s : ℝ) + 1)) / D.Y)) ≤ 3 / 2 * D.Y * b * (1 / √((s : ℝ) + 1)) := by
      calc _ = 4 * D.Y * b * (1 / √(8 * ((s : ℝ) + 1))) := by field_simp
        _ ≤ 4 * D.Y * b * (3 / 8 * (1 / √((s : ℝ) + 1))) := mul_le_mul_of_nonneg_left e3 (by positivity)
        _ = _ := by ring
    calc _ = D.rough (spr h₀) β w ^ 2 * (4 * D.Y ^ 2 * a * (1 / ((s : ℝ) + 1)) + 4 * D.Y ^ 2 * (b * (1 / √(8 * ((s : ℝ) + 1)) / D.Y))) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)
  refine (dues_sum hμ hβ (by positivity) (by positivity) one N).trans (le_of_eq ?_)
  congr 1; ring

/-- One direction by itself and others kicked: the best place's own share there is worth what it is alone, but for how far out the others are. -/
lemma _root_.Bamdp.FullBeliefAny.lone_form (A : Finset k) (a x : k → ℝ) (p : ℝ) {c b : ℝ} (hc : 0 < c) (hb : 0 ≤ b) (hab : ∑ j ∈ A, a j ^ 2 ≤ b * (c / 2)) :
    p ^ 2 ≤ (1 + b) * ((p + ∑ j ∈ A, a j * x j) ^ 2 + c / 2 * ∑ j ∈ A, x j ^ 2) := by
  set r := ∑ j ∈ A, a j * x j with hr
  set X := ∑ j ∈ A, x j ^ 2 with hX
  have X0 : 0 ≤ X := sum_nonneg fun _ _ => sq_nonneg _
  have h1 : r ^ 2 ≤ b * (c / 2 * X) := (sum_mul_sq_le_sq_mul_sq A a x).trans (by nlinarith [mul_le_mul_of_nonneg_right hab X0])
  have h2 : 0 ≤ c / 2 * X := by positivity
  rcases hb.eq_or_lt with rfl | hb'
  · have : r = 0 := by nlinarith [sq_nonneg r]
    rw [this]; nlinarith
  · have h3 : 0 ≤ (b * (p + r) + r) ^ 2 := sq_nonneg _
    have h4 : b * p ^ 2 ≤ b * ((1 + b) * ((p + r) ^ 2 + c / 2 * X)) := by nlinarith
    exact le_of_mul_le_mul_left h4 hb'

/-- How much the other directions blur what the best place tells of the lone one. -/
noncomputable def blur (D : Body k O) (c : ℝ) (h : St k) : ℝ := 1 + 12 * (Fintype.card k + 1) * (D.E * 1 * D.E * spr h).trace / c

/-- The width and height of one act's peak, `T` acts in. -/
lemma peak_size {y l σ τ : ℝ} (hY : 0 < y) (hl : 0 < l) (σ0 : 0 < σ) (h2 : σ ≤ τ) (s : ℕ) : 12 / (τ * √(√(8 * ((s : ℝ) + 1)) * y * l * (s + 1))) ≤ 12 * 23 / (48 * 4 * (√y * √l * σ)) * 5 * (1 / √√((s : ℝ) + 1) ^ 3) := by
  have hT : (0 : ℝ) < s + 1 := by positivity
  set t := √√((s : ℝ) + 1) with ht
  have t0 : 0 < t := Real.sqrt_pos.2 (Real.sqrt_pos.2 hT)
  have t2 : t ^ 2 = √((s : ℝ) + 1) := Real.sq_sqrt (Real.sqrt_nonneg _)
  have t4 : t ^ 4 = s + 1 := by rw [show t ^ 4 = (t ^ 2) ^ 2 by ring, t2, Real.sq_sqrt hT.le]
  have y0 : 0 < √y := Real.sqrt_pos.2 hY
  have l0 : 0 < √l := Real.sqrt_pos.2 hl
  have h1 : 192 / 115 * (√y * √l * t ^ 3) ≤ √(√(8 * ((s : ℝ) + 1)) * y * l * (s + 1)) := by
    refine Real.le_sqrt_of_sq_le ?_
    have g1 : (192 / 115 : ℝ) ^ 2 ≤ √8 := Real.le_sqrt_of_sq_le (by norm_num)
    have g2 : √(8 * ((s : ℝ) + 1)) * y * l * (s + 1) = √8 * (y * l * t ^ 6) := by
      rw [Real.sqrt_mul (by norm_num), ← t2, ← t4]; ring
    rw [g2, show (192 / 115 * (√y * √l * t ^ 3)) ^ 2 = (192 / 115) ^ 2 * (√y ^ 2 * √l ^ 2 * t ^ 6) by ring, Real.sq_sqrt hY.le, Real.sq_sqrt hl.le]
    exact mul_le_mul_of_nonneg_right g1 (by positivity)
  calc _ ≤ 12 / (σ * (192 / 115 * (√y * √l * t ^ 3))) := div_le_div_of_nonneg_left (by norm_num) (by positivity) (mul_le_mul h2 h1 (by positivity) (σ0.le.trans h2))
    _ = _ := by field_simp; norm_num

/-- One act in one world, one direction alone. -/
lemma lone_act (hβ : 0 ≤ β) (j₀ : k) {c l : ℝ} (hc : 0 < c) (hW : ∀ x : k → ℝ, c * ∑ j ∈ univ.erase j₀, x j ^ 2 ≤ x ⬝ᵥ D.W *ᵥ x) (hl : 0 < l) (hE : ∀ x : k → ℝ, l * x j₀ ^ 2 ≤ x ⬝ᵥ D.E *ᵥ x) (s : ℕ) (w : k → ℝ) :
    D.due (spr h₀) β (s + 1) w ≤ D.much β (6 * (Fintype.card k + 1)) h₀ ^ 2 * D.blur c h₀ * Real.exp ((w ⬝ᵥ (spr h₀)⁻¹ *ᵥ w) / (2 * (Fintype.card k + 1))) * (8 * D.Y ^ 2 / c * (∑ j ∈ univ.erase j₀, D.E j j) * (1 / ((s : ℝ) + 1)) + 4 * D.Y ^ 2 * D.E j₀ j₀ * (1 / (√(8 * ((s : ℝ) + 1)) * D.Y * l + (s + 1) * ((fun j => D.E j₀ j) ⬝ᵥ w) ^ 2))) := by
  have hY := D.hY
  set d := (Fintype.card k : ℝ) with hd
  have d0 : 0 ≤ d := Nat.cast_nonneg _
  set M := D.much β (6 * (d + 1)) h₀ with hM
  set B := D.blur c h₀ with hB
  set a := ∑ j ∈ univ.erase j₀, D.E j j with ha
  set u : k → ℝ := fun j => D.E j₀ j with hu
  have a0 : 0 ≤ a := sum_nonneg fun j _ => E_nn j
  have e0 : 0 < D.E j₀ j₀ := D.E_pos.diag_pos
  have tr0 := out_nn (D := D) h₀ (S := 1) PosDef.one
  have B0 : 0 ≤ B := by rw [hB, blur]; positivity
  set K : ℕ → ℝ := fun s => √(8 * ((s : ℝ) + 1)) * D.Y * l with hK
  have K0 : ∀ s, 0 < K s := fun s => by simp only [hK]; positivity
  change _ ≤ M ^ 2 * B * Real.exp ((w ⬝ᵥ (spr h₀)⁻¹ *ᵥ w) / (2 * (d + 1))) * (8 * D.Y ^ 2 / c * a * (1 / ((s : ℝ) + 1)) + 4 * D.Y ^ 2 * D.E j₀ j₀ * (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2)))
  have hT : (0 : ℝ) < s + 1 := by positivity
  set z := D.E *ᵥ w with hz
  set b := 2 / c * (z ⬝ᵥ z) with hb
  have zz : 0 ≤ z ⬝ᵥ z := by simpa using dotProduct_star_self_nonneg z
  have b0 : 0 ≤ b := by positivity
  have b1 : 0 < 1 + b := by linarith
  have q0 := form_nonneg (spr_pos h₀).inv w
  set q := w ⬝ᵥ (spr h₀)⁻¹ *ᵥ w with hq
  set P := K s + (s + 1) * (u ⬝ᵥ w) ^ 2 with hP
  have P0 : 0 < P := by have := K0 s; positivity
  set e : k → ℝ := fun j => if j = j₀ then P / (1 + b) else (s + 1) * c / 2 with he
  have hd0 : ∀ j, 0 < e j := fun j => by simp only [he]; split_ifs <;> positivity
  have split : ∀ f : k → ℝ, ∑ j, f j = f j₀ + ∑ j ∈ univ.erase j₀, f j := fun f => (add_sum_erase univ f (mem_univ j₀)).symm
  have h1 : ∀ x : k → ℝ, ∑ j, e j * x j ^ 2 ≤ x ⬝ᵥ D.seen (s + 1) w *ᵥ x := fun x => by
    rw [seen_form, split]
    have g1 : ∑ j ∈ univ.erase j₀, e j * x j ^ 2 = (s + 1) * (c / 2 * ∑ j ∈ univ.erase j₀, x j ^ 2) := by
      rw [mul_sum, mul_sum]; refine sum_congr rfl fun j hj => ?_
      simp only [he, ne_of_mem_erase hj, ite_false]; ring
    have g2 : e j₀ = P / (1 + b) := by simp only [he, ite_true]
    have g3 : x ⬝ᵥ z = u ⬝ᵥ w * x j₀ + ∑ j ∈ univ.erase j₀, z j * x j := by
      rw [dotProduct_comm, dotProduct, split]; rfl
    have g4 : ∑ j ∈ univ.erase j₀, z j ^ 2 ≤ b * (c / 2) := by
      have : b * (c / 2) = ∑ j, z j ^ 2 := by rw [hb, show z ⬝ᵥ z = ∑ j, z j ^ 2 from sum_congr rfl fun j _ => (sq _).symm]; field_simp
      rw [this]; exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => sq_nonneg _
    have g5 := lone_form (univ.erase j₀) z x (u ⬝ᵥ w * x j₀) hc b0 g4
    rw [← g3] at g5
    rw [g1, g2]
    have g6 : P / (1 + b) * x j₀ ^ 2 ≤ K s * x j₀ ^ 2 + (s + 1) * ((x ⬝ᵥ z) ^ 2 + c / 2 * ∑ j ∈ univ.erase j₀, x j ^ 2) := by
      rw [div_mul_eq_mul_div, div_le_iff₀ b1]
      have g7 := mul_le_mul_of_nonneg_left g5 hT.le
      have g8 : 0 ≤ b * (K s * x j₀ ^ 2) := mul_nonneg b0 (mul_nonneg (K0 s).le (sq_nonneg _))
      rw [hP]; nlinarith
    have g9 := mul_le_mul_of_nonneg_left (hW x) hT.le
    have g10 := mul_le_mul_of_nonneg_left (hE x) (by positivity : 0 ≤ √(8 * ((s : ℝ) + 1)) * D.Y)
    have g11 : K s * x j₀ ^ 2 = √(8 * ((s : ℝ) + 1)) * D.Y * (l * x j₀ ^ 2) := by simp only [hK]; ring
    linarith
  refine (due_le hT w hd0 h1).trans ?_
  have e1 : ∑ j, D.E j j / e j = D.E j₀ j₀ * (1 + b) / P + 2 / c * a * (1 / ((s : ℝ) + 1)) := by
    have g1 : ∑ j ∈ univ.erase j₀, D.E j j / e j = 2 / c * a * (1 / ((s : ℝ) + 1)) := by
      rw [ha, mul_sum, sum_mul]; refine sum_congr rfl fun j hj => ?_
      simp only [he, ne_of_mem_erase hj, ite_false]; field_simp
    rw [split fun j => D.E j j / e j, g1]
    simp only [he, ite_true]; congr 1; field_simp
  rw [e1]
  have r2 := rough_le (D := D) hβ h₀ (by positivity : 0 < 6 * (d + 1)) w
  have hb2 : 1 + b ≤ B * Real.exp (q / (6 * (d + 1))) := by
    have g1 := out (D := D) h₀ (S := 1) PosDef.one w
    rw [one_mulVec, ← hz, ← hq] at g1
    have g2 := line_exp (p := 1) (r := 2 / c * (D.E * 1 * D.E * spr h₀).trace) (q := q) (n := 6 * (d + 1)) zero_le_one (by positivity) q0 (by positivity)
    have g3 := mul_le_mul_of_nonneg_left g1 (by positivity : 0 ≤ 2 / c)
    have g4 : 1 + 6 * (d + 1) * (2 / c * (D.E * 1 * D.E * spr h₀).trace) = B := by rw [hB, blur]; ring
    rw [g4] at g2
    calc 1 + b ≤ 1 + 2 / c * (D.E * 1 * D.E * spr h₀).trace * q := by rw [hb]; linarith
      _ ≤ _ := g2
  have r3 : D.rough (spr h₀) β w ^ 2 * (1 + b) ≤ M ^ 2 * B * Real.exp (q / (2 * (d + 1))) := by
    refine (mul_le_mul r2 hb2 b1.le (by positivity)).trans (le_of_eq ?_)
    rw [show M ^ 2 * Real.exp (2 * (q / (6 * (d + 1)))) * (B * Real.exp (q / (6 * (d + 1)))) = M ^ 2 * B * (Real.exp (2 * (q / (6 * (d + 1)))) * Real.exp (q / (6 * (d + 1)))) by ring, ← Real.exp_add]
    congr 2; field_simp; ring
  have r4 := sq_nonneg (D.rough (spr h₀) β w)
  set R := D.rough (spr h₀) β w ^ 2 with hR
  set V := 8 * D.Y ^ 2 / c * a * (1 / ((s : ℝ) + 1)) with hV
  have V0 : 0 ≤ V := by positivity
  have U0 : 0 ≤ 4 * D.Y ^ 2 * D.E j₀ j₀ * (1 / P) := by positivity
  calc _ = R * (1 + b) * (4 * D.Y ^ 2 * D.E j₀ j₀ * (1 / P)) + R * V := by rw [hV]; ring
    _ ≤ R * (1 + b) * (4 * D.Y ^ 2 * D.E j₀ j₀ * (1 / P)) + R * (1 + b) * V := by nlinarith [mul_nonneg (mul_nonneg r4 b0) V0]
    _ = R * (1 + b) * (V + 4 * D.Y ^ 2 * D.E j₀ j₀ * (1 / P)) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right r3 (by positivity)

/-- **`N^(1/4)` for one direction that no kick reaches, if it is the only one**: there the best place's own share tells of itself, but in worlds where it is near nought. All others are kicked, `c` or harder, and cost a log. `v` isn't told, no part of it. -/
theorem dues_lone (hμ : h₀.1 = 0) (hβ : 0 ≤ β) (j₀ : k) {c l : ℝ} (hc : 0 < c) (hW : ∀ x : k → ℝ, c * ∑ j ∈ univ.erase j₀, x j ^ 2 ≤ x ⬝ᵥ D.W *ᵥ x) (hl : 0 < l) (hE : ∀ x : k → ℝ, l * x j₀ ^ 2 ≤ x ⬝ᵥ D.E *ᵥ x) (N : ℕ) :
    ∫⁻ w, bel h₀ w * ∑ s ∈ range N, ENNReal.ofReal (D.due (spr h₀) β (s + 1) w) ≤
      ENNReal.ofReal (2 * D.much β (6 * (Fintype.card k + 1)) h₀ ^ 2 * D.blur c h₀ * (8 * D.Y ^ 2 / c * (∑ j ∈ univ.erase j₀, D.E j j) * (1 + Real.log N) + 115 * D.Y * √D.Y * D.E j₀ j₀ / (√l * √((D.E * spr h₀ * D.E) j₀ j₀)) * √√N)) := by
  have hY := D.hY
  set d := (Fintype.card k : ℝ) with hd
  have d0 : 0 ≤ d := Nat.cast_nonneg _
  set M := D.much β (6 * (d + 1)) h₀ with hM
  set B := D.blur c h₀ with hB
  set a := ∑ j ∈ univ.erase j₀, D.E j j with ha
  set u : k → ℝ := fun j => D.E j₀ j with hu
  have a0 : 0 ≤ a := sum_nonneg fun j _ => E_nn j
  have e0 : 0 < D.E j₀ j₀ := D.E_pos.diag_pos
  have tr0 := out_nn (D := D) h₀ (S := 1) PosDef.one
  have B0 : 0 ≤ B := by rw [hB, blur]; positivity
  have uw : ∀ w : k → ℝ, (D.E *ᵥ w) j₀ = u ⬝ᵥ w := fun w => rfl
  have uC : (D.E * spr h₀ * D.E) j₀ j₀ = u ⬝ᵥ spr h₀ *ᵥ u := by
    have : u = D.E *ᵥ Pi.single j₀ 1 := by
      ext j; rw [mulVec_single_one, hu]; change D.E j₀ j = D.E j j₀
      conv_lhs => rw [← D.E_symm]
      rfl
    rw [entry (D.E * spr h₀ * D.E) j₀, ← mulVec_mulVec, ← this, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, D.E_symm, ← this]
  have u0 : 0 < u ⬝ᵥ spr h₀ *ᵥ u := by
    have h1 : u ≠ 0 := fun h => by have := congrFun h j₀; simp only [hu, Pi.zero_apply] at this; exact e0.ne' this
    simpa only [star_trivial] using (spr_pos h₀).dotProduct_mulVec_pos h1
  have uu : u ⬝ᵥ spr h₀ *ᵥ u ≤ u ⬝ᵥ spr (wide h₀) *ᵥ u := by
    rw [wide_spr, smul_mulVec, dotProduct_smul, smul_eq_mul]
    exact le_mul_of_one_le_left u0.le (le_add_of_nonneg_right (by positivity))
  set σ := √((D.E * spr h₀ * D.E) j₀ j₀) with hσ
  have σ0 : 0 < σ := by rw [hσ, uC]; exact Real.sqrt_pos.2 u0
  set K : ℕ → ℝ := fun s => √(8 * ((s : ℝ) + 1)) * D.Y * l with hK
  have K0 : ∀ s, 0 < K s := fun s => by simp only [hK]; positivity
  -- one act in one world
  have one : ∀ (s : ℕ) w, D.due (spr h₀) β (s + 1) w ≤ M ^ 2 * B * Real.exp ((w ⬝ᵥ (spr h₀)⁻¹ *ᵥ w) / (2 * (d + 1))) * (8 * D.Y ^ 2 / c * a * (1 / ((s : ℝ) + 1)) + 4 * D.Y ^ 2 * D.E j₀ j₀ * (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2))) := fun s w => lone_act hβ j₀ hc hW hl hE s w
  set G := M ^ 2 * B with hG
  have G0 : 0 ≤ G := by positivity
  clear_value G
  have mp : ∀ s : ℕ, Measurable fun w : k → ℝ => ENNReal.ofReal (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2)) := fun s => by
    simp only [one_div]
    exact (((((meas_dot measurable_const measurable_id).pow_const 2).const_mul _).const_add _).inv).ennreal_ofReal
  set v : ℕ → ℝ := fun s => 8 * D.Y ^ 2 / c * a * (1 / ((s : ℝ) + 1)) with hv
  have v0 : ∀ s, 0 ≤ v s := fun s => by simp only [hv]; positivity
  have pt : ∀ w, bel h₀ w * ∑ s ∈ range N, ENNReal.ofReal (D.due (spr h₀) β (s + 1) w) ≤ ENNReal.ofReal (2 * G) * ∑ s ∈ range N, (bel (wide h₀) w * ENNReal.ofReal (v s) + ENNReal.ofReal (4 * D.Y ^ 2 * D.E j₀ j₀) * (bel (wide h₀) w * ENNReal.ofReal (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2)))) := fun w => by
    rw [mul_sum, mul_sum]
    refine sum_le_sum fun s _ => ?_
    have p0 : 0 ≤ 1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2) := by have := K0 s; positivity
    calc _ ≤ bel h₀ w * ENNReal.ofReal (G * Real.exp ((w ⬝ᵥ (spr h₀)⁻¹ *ᵥ w) / (2 * (d + 1))) * (v s + 4 * D.Y ^ 2 * D.E j₀ j₀ * (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2)))) := mul_le_mul_right (ENNReal.ofReal_le_ofReal (one s w)) _
      _ = ENNReal.ofReal G * (bel h₀ w * ENNReal.ofReal (Real.exp ((w ⬝ᵥ (spr h₀)⁻¹ *ᵥ w) / (2 * (d + 1))))) * (ENNReal.ofReal (v s) + ENNReal.ofReal (4 * D.Y ^ 2 * D.E j₀ j₀) * ENNReal.ofReal (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2))) := by
        rw [ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul G0, ENNReal.ofReal_add (v0 s) (by positivity), ENNReal.ofReal_mul (by positivity : 0 ≤ 4 * D.Y ^ 2 * D.E j₀ j₀)]; ring
      _ ≤ ENNReal.ofReal G * (ENNReal.ofReal 2 * bel (wide h₀) w) * (ENNReal.ofReal (v s) + ENNReal.ofReal (4 * D.Y ^ 2 * D.E j₀ j₀) * ENNReal.ofReal (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2))) := mul_le_mul_left (mul_le_mul_right (wide_bel h₀ hμ w) _) _
      _ = _ := by rw [ENNReal.ofReal_mul (show (0 : ℝ) ≤ 2 by norm_num)]; ring
  have peak : ∀ s : ℕ, 12 / (√(u ⬝ᵥ spr (wide h₀) *ᵥ u) * √(K s * (s + 1))) ≤ 12 * 23 / (48 * 4 * (√D.Y * √l * σ)) * 5 * (1 / √√((s : ℝ) + 1) ^ 3) := fun s => peak_size hY hl σ0 (by rw [hσ, uC]; exact Real.sqrt_le_sqrt uu) s
  calc _ ≤ ∫⁻ w, ENNReal.ofReal (2 * G) * ∑ s ∈ range N, (bel (wide h₀) w * ENNReal.ofReal (v s) + ENNReal.ofReal (4 * D.Y ^ 2 * D.E j₀ j₀) * (bel (wide h₀) w * ENNReal.ofReal (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2)))) := lintegral_mono pt
    _ = ENNReal.ofReal (2 * G) * ∑ s ∈ range N, (ENNReal.ofReal (v s) + ENNReal.ofReal (4 * D.Y ^ 2 * D.E j₀ j₀) * ∫⁻ w, bel (wide h₀) w * ENNReal.ofReal (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2))) := by
      have m1 : ∀ s : ℕ, Measurable fun w => bel (wide h₀) w * ENNReal.ofReal (v s) := fun s => (bel_meas _).mul_const _
      have m2 : ∀ s : ℕ, Measurable fun w => bel (wide h₀) w * ENNReal.ofReal (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2)) := fun s => (bel_meas _).mul (mp s)
      have m3 : ∀ s : ℕ, Measurable fun w => bel (wide h₀) w * ENNReal.ofReal (v s) + ENNReal.ofReal (4 * D.Y ^ 2 * D.E j₀ j₀) * (bel (wide h₀) w * ENNReal.ofReal (1 / (K s + (s + 1) * (u ⬝ᵥ w) ^ 2))) := fun s => (m1 s).add ((m2 s).const_mul _)
      rw [lintegral_const_mul _ (Finset.measurable_sum _ fun s _ => m3 s), lintegral_finsetSum _ fun s _ => m3 s]
      congr 1; refine sum_congr rfl fun s _ => ?_
      rw [lintegral_add_left (m1 s), lintegral_mul_const _ (bel_meas _), bel_one, one_mul, lintegral_const_mul _ (m2 s)]
    _ ≤ ENNReal.ofReal (2 * G) * ∑ s ∈ range N, ENNReal.ofReal (v s + 4 * D.Y ^ 2 * D.E j₀ j₀ * (12 * 23 / (48 * 4 * (√D.Y * √l * σ)) * 5 * (1 / √√((s : ℝ) + 1) ^ 3))) := by
      refine mul_le_mul_right (sum_le_sum fun s _ => ?_) _
      rw [ENNReal.ofReal_add (v0 s) (by positivity), ENNReal.ofReal_mul (by positivity : 0 ≤ 4 * D.Y ^ 2 * D.E j₀ j₀)]
      exact add_le_add le_rfl (mul_le_mul_right ((peak_mean (wide h₀) u (u0.trans_le uu) (K0 s) (by positivity)).trans (ENNReal.ofReal_le_ofReal (peak s))) _)
    _ ≤ _ := by
      rw [← ENNReal.ofReal_sum_of_nonneg fun s _ => add_nonneg (v0 s) (by positivity), ← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      rw [show 2 * M ^ 2 * B = 2 * G by rw [hG]; ring]
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      have y0 : 0 < √D.Y := Real.sqrt_pos.2 hY
      have y2 : D.Y = √D.Y ^ 2 := (Real.sq_sqrt hY.le).symm
      have l0 : 0 < √l := Real.sqrt_pos.2 hl
      simp only [hv]
      rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum]
      refine add_le_add (mul_le_mul_of_nonneg_left (sum_inv N) (by positivity)) ?_
      calc _ ≤ 4 * D.Y ^ 2 * D.E j₀ j₀ * (12 * 23 / (48 * 4 * (√D.Y * √l * σ)) * 5 * (4 * √√N)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (sum_quarter N) (by positivity)) (by positivity)
        _ = _ := by
          have : D.Y ^ 2 / √D.Y = D.Y * √D.Y := by rw [div_eq_iff y0.ne']; rw [mul_assoc, Real.mul_self_sqrt hY.le, sq]
          calc _ = 115 * (D.Y ^ 2 / √D.Y) * D.E j₀ j₀ / (√l * σ) * √√N := by field_simp; ring
            _ = _ := by rw [this]; ring
end Body
end Comes
/-! ### The agents, and what they come to -/

section Agents
namespace Body
variable {D : Body k O} {β : ℝ} {σ : ℕ → St k → L → k → ℝ} {h₀ : St k}

lemma lot_is_toss (f : (k → Bool) → ℝ) : lot f = toss f := by
  simp only [lot, toss, Fintype.card_fun, Fintype.card_bool]; push_cast; simp

lemma coin_meas (t : ℕ) (ε : k → Bool) : Measurable fun h : St k => D.coin t h ε :=
  meas_mulVec measurable_const (measurable_fst.add (meas_mulVec (measurable_subtypeVal.comp measurable_snd) measurable_const))

/-- The coins are no worse than themselves. -/
lemma coin_fair : D.Fair D.coin := fun _ _ => (lot_is_toss _).le

lemma score_meas (T : ℝ) {p : St k → k → ℝ} (hp : Measurable p) : Measurable fun h => D.score T h (p h) := by
  have h1 : Measurable fun h : St k => p h - D.E *ᵥ h.1 := hp.sub (meas_mulVec measurable_const measurable_fst)
  have h2 : ∀ o, Measurable fun h : St k => (D.E * Belief.stepP (D.Y ^ 2) (p h + D.κ o) (spr h)).trace := fun o => by
    have h4 : Measurable fun h : St k => pot (D.Y ^ 2) (p h + D.κ o) h.2.1 := pot_meas (hp.add_const _) (measurable_subtypeVal.comp measurable_snd) _
    have h3 : Measurable fun h : St k => Belief.stepP (D.Y ^ 2) (p h + D.κ o) (spr h) := by
      refine meas_matrix fun i j => ?_
      have e : ∀ h : St k, Belief.stepP (D.Y ^ 2) (p h + D.κ o) (spr h) i j = ∑ l, pot (D.Y ^ 2) (p h + D.κ o) h.2.1 i l * pot (D.Y ^ 2) (p h + D.κ o) h.2.1 j l := fun h => by rw [spr, ← pot_step D.v_pos, Matrix.mul_apply]; rfl
      simp only [e]
      exact Finset.measurable_sum _ fun l _ => (meas_entry h4 i l).mul (meas_entry h4 j l)
    simp only [trace, diag_apply, Matrix.mul_apply]
    exact Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => (meas_entry h3 j i).const_mul _
  exact ((meas_dot h1 (meas_mulVec measurable_const h1)).div_const 2).add ((Finset.measurable_sum _ fun o _ => (h2 o).const_mul _).const_mul _)

/-- The places looked through: the coins' and any others one may think of, finitely many. -/
noncomputable def place {X : Type*} (D : Body k O) (more : X → ℕ → St k → k → ℝ) (t : ℕ) (h : St k) : (k → Bool) ⊕ X → k → ℝ
  | .inl ε => D.coin t h ε
  | .inr x => more x t h

/-- **The best by the one price**, out of the coins' places and any others: no lots. -/
noncomputable def best {X : Type*} [Fintype X] (D : Body k O) (more : X → ℕ → St k → k → ℝ) (t : ℕ) (h : St k) (_ : Unit) : k → ℝ :=
  D.place more t h (least (fun h i => D.score (t + 1) h (D.place more t h i)) h)

variable {X : Type*} [Fintype X] {more : X → ℕ → St k → k → ℝ}

lemma place_meas (hm : ∀ x t, Measurable (more x t)) (t : ℕ) (i) : Measurable fun h => D.place more t h i := by
  rcases i with ε | x
  · exact coin_meas t ε
  · exact hm x t

lemma best_spec (hm : ∀ x t, Measurable (more x t)) (t : ℕ) : (∀ V : (k → Bool) ⊕ X → ℝ, Measurable fun h => V (least (fun h i => D.score (t + 1) h (D.place more t h i)) h)) ∧ ∀ h i, D.score (t + 1) h (D.best more t h ()) ≤ D.score (t + 1) h (D.place more t h i) := by
  have ms : ∀ i, Measurable fun h => D.score (t + 1) h (D.place more t h i) := fun i => score_meas _ (place_meas hm t i)
  have e1 : least (fun h i => D.score (t + 1) h (D.place more t h i)) = (least_ex ms).choose := dite_eq_left ms
  have h1 := (least_ex ms).choose_spec
  rw [← e1] at h1
  exact h1

lemma best_meas (hm : ∀ x t, Measurable (more x t)) (t : ℕ) (l : Unit) : Measurable fun h => D.best more t h l := by
  classical
  have h1 := (best_spec (D := D) hm t).1
  refine Measurable.of_eval fun j => ?_
  have e : (fun h => D.best more t h l j) = fun h => ∑ i, (if least (fun h i => D.score (t + 1) h (D.place more t h i)) h = i then (1 : ℝ) else 0) * D.place more t h i j := by
    funext h; simp [best]
  rw [e]
  exact Finset.measurable_sum _ fun i _ => (h1 fun g => if g = i then (1 : ℝ) else 0).mul ((measurable_pi_apply j).comp (place_meas hm t i))

lemma best_fair (hm : ∀ x t, Measurable (more x t)) : D.Fair (D.best more) := fun t h => by
  have h1 := (best_spec (D := D) hm t).2 h
  have e : (lot fun l => D.score (t + 1) h (D.best more t h l)) = D.score (t + 1) h (D.best more t h ()) := by simp [lot]
  rw [e, ← toss_const (k := k) (D.score (t + 1) h (D.best more t h ()))]
  exact toss_le fun ε => h1 (.inl ε)

variable [Nonempty k]

/-- **Kicked and not kicked**, for any agent no worse than the coins by the one price. -/
theorem fair_apart (hβ : ∀ o, D.κ o ⬝ᵥ spr h₀ *ᵥ D.κ o ≤ β) (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : D.Fair σ) (hμ : h₀.1 = 0) {A : Finset k} {c l : k → ℝ} (hc : ∀ j ∈ A, 0 < c j) (hW : ∀ x : k → ℝ, ∑ j ∈ A, c j * x j ^ 2 ≤ x ⬝ᵥ D.W *ᵥ x) (hl : ∀ j, 0 < l j) (hE : ∀ x : k → ℝ, ∑ j, l j * x j ^ 2 ≤ x ⬝ᵥ D.E *ᵥ x) (N : ℕ) :
    ∫⁻ w, bel h₀ w * D.lost σ N 0 w h₀ ≤
      ENNReal.ofReal (2 * D.much β (4 * (Fintype.card k + 1)) h₀ ^ 2 * (4 * D.Y ^ 2 * (1 + Real.log N) * ∑ j ∈ A, D.E j j / c j + 3 * D.Y * √N * ∑ j ∈ Aᶜ, D.E j j / l j)) :=
  (fair_loses hβ hσ hf N).trans (dues_apart hμ ((form_nonneg (spr_pos h₀) _).trans (hβ (Classical.arbitrary O))) hc hW hl hE N)

/-- **One direction alone**, the same way. -/
theorem fair_lone (hβ : ∀ o, D.κ o ⬝ᵥ spr h₀ *ᵥ D.κ o ≤ β) (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : D.Fair σ) (hμ : h₀.1 = 0) (j₀ : k) {c l : ℝ} (hc : 0 < c) (hW : ∀ x : k → ℝ, c * ∑ j ∈ univ.erase j₀, x j ^ 2 ≤ x ⬝ᵥ D.W *ᵥ x) (hl : 0 < l) (hE : ∀ x : k → ℝ, l * x j₀ ^ 2 ≤ x ⬝ᵥ D.E *ᵥ x) (N : ℕ) :
    ∫⁻ w, bel h₀ w * D.lost σ N 0 w h₀ ≤
      ENNReal.ofReal (2 * D.much β (6 * (Fintype.card k + 1)) h₀ ^ 2 * D.blur c h₀ * (8 * D.Y ^ 2 / c * (∑ j ∈ univ.erase j₀, D.E j j) * (1 + Real.log N) + 115 * D.Y * √D.Y * D.E j₀ j₀ / (√l * √((D.E * spr h₀ * D.E) j₀ j₀)) * √√N)) :=
  (fair_loses hβ hσ hf N).trans (dues_lone hμ ((form_nonneg (spr_pos h₀) _).trans (hβ (Classical.arbitrary O))) j₀ hc hW hl hE N)

/-- **`3 Y √N` a direction in every body of this kind**, whatever is kicked and whatever the shape of `Q`. -/
theorem fair_root (hβ : ∀ o, D.κ o ⬝ᵥ spr h₀ *ᵥ D.κ o ≤ β) (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : D.Fair σ) (hμ : h₀.1 = 0) (N : ℕ) :
    ∫⁻ w, bel h₀ w * D.lost σ N 0 w h₀ ≤ ENNReal.ofReal (2 * D.much β (4 * (Fintype.card k + 1)) h₀ ^ 2 * (3 * D.Y * Fintype.card k * √N)) :=
  (fair_loses hβ hσ hf N).trans (dues_root hμ ((form_nonneg (spr_pos h₀) _).trans (hβ (Classical.arbitrary O))) N)

lemma some_reach (D : Body k O) (h₀ : St k) : ∃ β, ∀ o, D.κ o ⬝ᵥ spr h₀ *ᵥ D.κ o ≤ β :=
  ⟨∑ o, D.κ o ⬝ᵥ spr h₀ *ᵥ D.κ o, fun o => single_le_sum (f := fun o => D.κ o ⬝ᵥ spr h₀ *ᵥ D.κ o) (fun _ _ => form_nonneg (spr_pos h₀) _) (mem_univ o)⟩

/-- A form is no less than the squares, by the trace of its inverse. -/
lemma _root_.Bamdp.FullBeliefAny.low {P : Matrix k k ℝ} (hP : P.PosDef) : 0 < (P⁻¹).trace⁻¹ ∧ ∀ x : k → ℝ, ∑ j, (P⁻¹).trace⁻¹ * x j ^ 2 ≤ x ⬝ᵥ P *ᵥ x := by
  have t0 : 0 < (P⁻¹).trace := hP.inv.trace_pos
  refine ⟨inv_pos.2 t0, fun x => ?_⟩
  rw [← mul_sum, inv_mul_le_iff₀ t0, trace, sum_mul]
  refine sum_le_sum fun j _ => ?_
  have h1 := form_nonneg hP.inv
  have h2 : ∀ s : ℝ, 2 * s * x j - s ^ 2 * (P⁻¹).diag j ≤ x ⬝ᵥ P *ᵥ x := fun s => by
    have h3 := upto hP.inv x (Pi.single j s)
    rw [nonsing_inv_nonsing_inv P hP.det_pos.ne'.isUnit, dotProduct_single] at h3
    have e : Pi.single j s ⬝ᵥ P⁻¹ *ᵥ Pi.single j s = s ^ 2 * (P⁻¹).diag j := by simp; ring
    rw [e] at h3; linarith
  have d0 : 0 < (P⁻¹).diag j := hP.inv.diag_pos
  have h3 := h2 (x j / (P⁻¹).diag j)
  have e : 2 * (x j / (P⁻¹).diag j) * x j - (x j / (P⁻¹).diag j) ^ 2 * (P⁻¹).diag j = x j ^ 2 / (P⁻¹).diag j := by field_simp; ring
  rw [e, div_le_iff₀ d0] at h3; linarith

variable (hσ : ∀ t l, Measurable fun h => σ t h l) (hf : D.Fair σ) (hμ : h₀.1 = 0)
include hσ hf hμ

/-- **A log where every direction is kicked.** -/
theorem fair_log (kicked : D.W.PosDef) : ∃ K : ℝ, ∀ N : ℕ, ∫⁻ w, bel h₀ w * D.lost σ N 0 w h₀ ≤ ENNReal.ofReal (K * (1 + Real.log N)) := by
  obtain ⟨β, hβ⟩ := some_reach D h₀
  obtain ⟨l0, hl⟩ := low D.E_pos
  obtain ⟨c0, hc⟩ := low kicked
  refine ⟨2 * D.much β (4 * (Fintype.card k + 1)) h₀ ^ 2 * (4 * D.Y ^ 2 * ∑ j, D.E j j / (D.W⁻¹).trace⁻¹), fun N => (fair_apart hβ hσ hf hμ (A := univ) (c := fun _ => (D.W⁻¹).trace⁻¹) (l := fun _ => (D.E⁻¹).trace⁻¹) (fun _ _ => c0) hc (fun _ => l0) hl N).trans (le_of_eq ?_)⟩
  rw [compl_univ, sum_empty, mul_zero, add_zero]; congr 1; ring

/-- **`N^(1/4)` where one direction is not kicked and all others are** (or there are no others). -/
theorem fair_quarter (j₀ : k) {c : ℝ} (hc : 0 < c) (hW : ∀ x : k → ℝ, c * ∑ j ∈ univ.erase j₀, x j ^ 2 ≤ x ⬝ᵥ D.W *ᵥ x) : ∃ K : ℝ, ∀ N : ℕ, 0 < N → ∫⁻ w, bel h₀ w * D.lost σ N 0 w h₀ ≤ ENNReal.ofReal (K * (N : ℝ) ^ (1 / 4 : ℝ)) := by
  obtain ⟨β, hβ⟩ := some_reach D h₀
  obtain ⟨l0, hl⟩ := low D.E_pos
  set l := (D.E⁻¹).trace⁻¹ with hl'
  have hE : ∀ x : k → ℝ, l * x j₀ ^ 2 ≤ x ⬝ᵥ D.E *ᵥ x := fun x => (single_le_sum (f := fun j => l * x j ^ 2) (fun j _ => mul_nonneg l0.le (sq_nonneg _)) (mem_univ j₀)).trans (hl x)
  set G := 2 * D.much β (6 * (Fintype.card k + 1)) h₀ ^ 2 * D.blur c h₀ with hG
  set a := 8 * D.Y ^ 2 / c * ∑ j ∈ univ.erase j₀, D.E j j with ha
  set b := 115 * D.Y * √D.Y * D.E j₀ j₀ / (√l * √((D.E * spr h₀ * D.E) j₀ j₀)) with hb
  have hY := D.hY
  have G0 : 0 ≤ G := by
    have := out_nn (D := D) h₀ (S := 1) PosDef.one
    rw [hG, blur]; positivity
  have a0 : 0 ≤ a := mul_nonneg (by positivity) (sum_nonneg fun j _ => E_nn j)
  refine ⟨G * (5 * a + b), fun N hN => (fair_lone hβ hσ hf hμ j₀ hc hW l0 hE N).trans (ENNReal.ofReal_le_ofReal ?_)⟩
  have N0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have N1 : (1 : ℝ) ≤ N := by exact_mod_cast hN
  set r := (N : ℝ) ^ (1 / 4 : ℝ) with hr
  have r1 : 1 ≤ r := Real.one_le_rpow N1 (by norm_num)
  have e1 : √√(N : ℝ) = r := by rw [hr, Real.sqrt_eq_rpow, Real.sqrt_eq_rpow, ← Real.rpow_mul N0.le]; norm_num
  have e2 : Real.log N ≤ 4 * r := by
    have h1 := Real.log_le_sub_one_of_pos (by linarith : 0 < r)
    rw [hr, Real.log_rpow N0, ← hr] at h1; linarith
  rw [e1]
  calc G * (a * (1 + Real.log N) + b * r) ≤ G * (a * (5 * r) + b * r) := mul_le_mul_of_nonneg_left (add_le_add (mul_le_mul_of_nonneg_left (by linarith) a0) le_rfl) G0
    _ = _ := by ring
end Body

/-! ### It is the body of `LinearFloor` where acts are free and reach everywhere -/

/-- In `Moves` with `R = 0` and `B` with an inverse, what an act lacks (`lacks_any`) is `short` of the place it means to come to, at every place and with any number of acts to go. `A` is gone. -/
theorem free_lacks (D : Body k O) (P : Moves k k) (hR : P.R = 0) (hB : IsUnit P.B.det) (hQ : P.Q = D.Q) (n : ℕ) (x v a : k → ℝ) :
    (a - P.best n x v) ⬝ᵥ P.M n *ᵥ (a - P.best n x v) / 2 = D.short v (P.A *ᵥ x + P.B *ᵥ a) := by
  have hp : P.Q.PosDef := hQ ▸ D.hQ
  have h1 := P.goes n x v
  have h2 := LinearFloor.free_goes (D := P) hR hB hp n
  rw [LinearFloor.aims, ← Matrix.mul_assoc] at h2
  rw [LinearFloor.free_left hR hB hp, zero_mulVec, zero_add, h2, hQ] at h1
  have h3 : P.A *ᵥ x + P.B *ᵥ a - D.E *ᵥ v = P.B *ᵥ (a - P.best n x v) := by
    rw [mulVec_sub, Body.E, ← h1]; abel
  rw [Body.short, h3, LinearFloor.free_M hR hB hp, hQ, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec _ P.Bᵀ, vecMul_transpose]

/-- and any place can be meant. -/
theorem free_means (P : Moves k k) (hB : IsUnit P.B.det) (x z : k → ℝ) : P.A *ᵥ x + P.B *ᵥ (P.B⁻¹ *ᵥ (z - P.A *ᵥ x)) = z := by
  rw [mulVec_mulVec, mul_nonsing_inv _ hB, one_mulVec]; abel
end Agents
end FullBeliefAny
end Bamdp

#print axioms Bamdp.FullBeliefAny.pot_step
#print axioms Bamdp.FullBeliefAny.Body.fair_from
#print axioms Bamdp.FullBeliefAny.Body.fair_loses
#print axioms Bamdp.FullBeliefAny.Body.fair_apart
#print axioms Bamdp.FullBeliefAny.Body.fair_lone
#print axioms Bamdp.FullBeliefAny.Body.fair_root
#print axioms Bamdp.FullBeliefAny.Body.fair_log
#print axioms Bamdp.FullBeliefAny.Body.fair_quarter
#print axioms Bamdp.FullBeliefAny.Body.coin_fair
#print axioms Bamdp.FullBeliefAny.Body.best_fair
#print axioms Bamdp.FullBeliefAny.Body.best_meas
#print axioms Bamdp.FullBeliefAny.free_lacks
