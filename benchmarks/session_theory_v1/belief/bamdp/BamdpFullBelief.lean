import BamdpLinearBody
import BamdpRate

/-!
# The agent with its full belief

The body of `BamdpLinearBody` (`Law`: known moves, `v` hidden, circles of two like directions, kicks `± δ`), one unbroken life, pay with normal chance `Y`, a normal prior. The belief is the exact filter over whole places: `C⁻¹ ← C⁻¹ + z zᵀ / Y²`, whoever brought `z` about. No width, no lots, no list beforehand.

**In short.** Pay by the mean, less what the filter would yet lose, **what living will show counted ahead**, is within a constant of any agent for every set of kicked directions. The simple form, acts left times what one act takes off the loss, is right where nothing is kicked and asks far too much where living shows enough.

**1. The price.** `ask`: a stray costs `toil · e²` and saves what it takes off `yet`, the certainty loss by the best plan of strays yet to come, with the kicks of all acts left in it.
* At first sight (`Asks`: `q s < n · c (r / P - r / (P + s))`): `eager_stops`, it stops at coverage `√(n c r / q)`, as `U` does. `eager_errs`: with `f` an act shown for nothing it still strays `J` times as long as `q (P + J (s + f))² < (N - J) c r`, so about `s / (s + f) · √N` is paid where a log is owed and no stray is worth it (`LinearBody.quiet`).
* `told_apart`: a place to either side of ANY mean, whatever was told before, leaves no more in each direction than half its telling would. So the price hangs on `C` and not on where the mean is.

**2. The mean's error.** `honest`: `E (x · v - x · mean)² = xᵀ C x` at each act, summed by any weights, whatever the acts were chosen by. Exact (`bayes`: the filter IS what is believed). It is what takes the width and its log away. `no_more`: costs that are no more act by act as believed are no more over the life. `own` is a record of this kind.

**3. The loss** (beside who is told, `lack`; in the mean over the prior).
* `full_loses`: at most `yet` at the start, and what lies outside the bounds `R` its mean is held in (`beyond_small`: a constant if `R² ≥ 2 S log N`).
* `circle_floor`: any agent's loss `B` in a circle has `run (Y² / S and what kicks bring + 2 k² / t · B) ≤ B`.
* `against_any`: **at most `12 K + K³` times ANY other agent's loss from the same belief** (13 where nothing is carried over), and that constant. For every `δ ≥ 0` circle by circle, so for every `k` of `d`; no `d`, `N`, `Y`, `δ` in the factor.
* `by_direction`: `k² / t · (S + 2 Y² / δ² · log (1 + N S δ² / (2 Y²)))` for a shown circle, `(4 + 3 k²) Y √N + (4 + k²) t s` for an open one. **How many are shown isn't in the bound for the open ones**, for one `Y`. Pay and doubt has one width for all, and what it loses in the open ones grows by the root of the width, so by `√(d / k)` (`width_costs` in `review/untilwrong/UntilWrongAdapts.lean`, for a still ball; for `k` of `d` by hand and drawn).

**Drawn** (jobs 47931, 47932, 47924; `1e6` acts, `Y = 4`, prior `S = s = 0.02`, `δ² = 0.5` where kicked, `k = t = 1`; loss, one error of the mean 1 to 16 in 100, 12 to 48 lives). "ahead": this agent, plans by the diagonal of `C`, signs by lot; "ahead, 1": the same without the factors 2 that only the proof needs. "doubt": the longest `v` within `(√d + √(2 log N))²`, narrower than the width proved in `BamdpDoubtAdapts`; "doubt, k": told which are open, and only these counted.

      d    body              floor    ahead    ahead, 1  first sight  near     doubt    doubt, k  certainty
      10   still             9050     42300    34300     34800        37500    71400    -         96400
      34   still             30800    165600   130900    128900       137800   203100   -         352000
      130  still             117600   595900   503500    507600       551200   699300   -         1300500
      10   kicked            500      990      990       1590         1020     5700     -         990
      34   kicked            1690     3500     3500      5380         3670     9840     -         3500
      130  kicked            6470     13400    13400     21000        17700    26100    -         13400
      10   2 open            2210     7760     7630      8320         8400     26200    20500     20900
      34   2 open            3400     12300    10600     11500        12400    36600    22200     22400
      130  2 open            8180     22500    19000     28400        23300    67000    32100     37100
      10   2 kicked          7340     34200    29800     25900        30500    61500    60100     76500
      34   2 kicked          29100    153200   126900    118000       128100   194900   191500    333000
      130  2 kicked          115900   596200   486700    492900        534600   680400   669500   1276800

  What the 2 open ones cost by themselves (less the shown ones' share of the row "kicked"): "ahead, 1" 6800, 7300, 5800 for `d = 10, 34, 130`; doubt 21600, 27300, 41200. `by_direction` gives 29500, 33900, 51600 for "2 open". At `1e5` acts no stray pays for itself with the proof's factors: the agent is certainty, and without them it is at most a tenth or so better.

**Axes not shared: does it get stuck?** `d = 2`, `Q = [[1, 1/2], [1/2, 3/2]]`, kicks along the first axis only, `Y = 1`, prior 1 (the body of `BamdpLinearFloor`'s check; here `C` whole, strays along either axis, 4000 lives, 480 at `1e6`). Loss at `1e4 / 1e5 / 1e6` acts:

      agent                              v = Q (1, 1)          v = Q (1, 0)         mean over the prior
      certainty                          574 / 2290 / 10900    34 / 100 / 278       638 / 4160 / 26500
      asks till 4 log t (told where)     18 / 23 / 25          65 / 162 / 420       38 / 98 / 397
      at first sight                     80 / 228 / 692        107 / 332 / 1080     82 / 232 / 696
      ahead, kicks counted               45 / 108 / 300        88 / 274 / 865       59 / 153 / 440
      ahead, kicks and the mean's place  22 / 27 / 30          89 / 278 / 881       35 / 65 / 125

  It does not get stuck: a direction not known has its price wherever the mean lies. But counting kicks alone it pays `√N` at an ordinary `v`, where its own mean place would have told enough. The last row counts that place too, as if the mean stayed where it is; nothing is proved of it, and at `v = Q (1, 0)`, where that place tells nothing, it asks as the others do.

**What breaks there** (by hand).
* The best place isn't along `v`, so it tells across `v`, and what living will show hangs on the mean, which isn't known beforehand. `yet` stays an upper bound with kicks alone, but no longer within a constant.
* The floor by pairs: the turn of `v` is no longer free of the best place. `BamdpLinearFloor` has what stays: `√N` where a plane that matters is reached by no kick.
* One direction dead by itself is known through the mean's own place (`N^(1/4)` in the mean: `quarter`, `review/untilwrong/UntilWrongLinearFloor.lean`); the `√N` here is due to circles.

## Limits
* The loss is in the mean over the normal prior, not in every world. The other agent starts from the same belief.
* `Y² ≥ zᵀ C z` for all places in reach (`Fit`; `start_ok`: `2 Σ S L² ≤ Y²`). `L` holds `R`, so `Y` must grow as `√d` and as `√(log N)`.
* Axes shared and the two directions of a circle alike; the start `C` diagonal and alike in pairs; `S / t² ≤ s`.
* Told: `D`, `δ`, `Y`, `N`, `S`, `s`, `R`. That is much: which directions are kicked is known, not found out.
* As defined, `yet` is a least over `(N + 1)^d` plans and an act over `3^d` strays. With `C` diagonal it goes by direction, as drawn; that cheap agent has the same bound (`cheap_any`, `review/untilwrong/UntilWrongFullBelief.lean`). Nothing is proved for "ahead, 1".
* The factor still has `K³`. Drawn over floor is 2 to 5.
* `lack` is what an act falls short by `Law.lack` of `BamdpLinearBody`, telescoped there for its own chance. That it is the whole loss in pay is `paid` in the review file.
* No agent here that needn't be told what living shows, as pay and doubt needn't.

New against the older files: the filter in place of lots, the floor for any record with a filter, `told_apart`, the price counted ahead on matrices. From memory, not looked up: that the Bayes mean's error is `C` whatever the acts is textbook (Kalman; LQG); price as information per cost is near knowledge gradient (Frazier, Powell) and information-directed sampling (Russo, Van Roy). I know of no bound within a constant for `k` of `d` directions shown, and didn't search.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace FullBelief
open NearBestMoves OnePrice LinearBody Gaussian

/-! ### Means over finitely many lots -/

section Mid
variable {O : Type*} [Fintype O] [Nonempty O]

/-- The even mean. -/
noncomputable def mid (F : O → ℝ≥0∞) : ℝ≥0∞ := ∑ o, (Fintype.card O : ℝ≥0∞)⁻¹ * F o

lemma mid_mono {F G : O → ℝ≥0∞} (h : ∀ o, F o ≤ G o) : mid F ≤ mid G := sum_le_sum fun o _ => mul_le_mul_right (h o) _
lemma mid_add (F G : O → ℝ≥0∞) : mid (fun o => F o + G o) = mid F + mid G := by simp only [mid, mul_add, sum_add_distrib]
lemma mid_mul (c : ℝ≥0∞) (F : O → ℝ≥0∞) : mid (fun o => c * F o) = c * mid F := by
  simp only [mid, mul_sum]; exact sum_congr rfl fun _ _ => by ring
lemma mid_const (c : ℝ≥0∞) : mid (fun _ : O => c) = c := by
  have h0 : (Fintype.card O : ℝ≥0∞) ≠ 0 := by simp
  rw [mid, sum_const, card_univ, nsmul_eq_mul, ← mul_assoc, ENNReal.mul_inv_cancel h0 (by simp), one_mul]
lemma mid_sum {ι : Type*} (s : Finset ι) (F : ι → O → ℝ≥0∞) : mid (fun o => ∑ i ∈ s, F i o) = ∑ i ∈ s, mid (F i) := by
  simp only [mid, mul_sum]; exact sum_comm
lemma mid_meas {X : Type*} [MeasurableSpace X] {F : X → O → ℝ≥0∞} (h : ∀ o, Measurable fun x => F x o) : Measurable fun x => mid (F x) :=
  Finset.measurable_sum _ fun o _ => (h o).const_mul _
lemma mid_int {X : Type*} [MeasurableSpace X] (μ : Measure X) {F : X → O → ℝ≥0∞} (h : ∀ o, Measurable fun x => F x o) : ∫⁻ x, mid (F x) ∂μ = mid fun o => ∫⁻ x, F x o ∂μ := by
  simp only [mid]
  rw [lintegral_finsetSum _ fun o _ => (h o).const_mul _]
  exact sum_congr rfl fun o _ => lintegral_const_mul _ (h o)

lemma mid_toss {k : Type*} [Fintype k] [DecidableEq k] {F : (k → Bool) → ℝ} (h : ∀ ε, 0 ≤ F ε) : mid (fun ε => ENNReal.ofReal (F ε)) = ENNReal.ofReal (toss F) := by
  rw [toss, ENNReal.ofReal_sum_of_nonneg fun ε _ => mul_nonneg (by positivity) (h ε), mid]
  refine sum_congr rfl fun ε _ => ?_
  rw [ENNReal.ofReal_mul (by positivity)]
  congr 1
  rw [Fintype.card_fun, Fintype.card_bool, one_div, inv_pow, ENNReal.ofReal_inv_of_pos (by positivity)]
  norm_num
end Mid

/-! ### The life, and the belief along it -/

variable {m : ℕ} {W H : Type*} [Fintype W] [Nonempty W] [MeasurableSpace H] {Y : ℝ}

/-- A place, or a world: a number for each direction. -/
abbrev Vec (m : ℕ) := Fin m × Bool → ℝ

/-- A record of any kind that holds at least where one is and the filter over whole places: spread `C` and mean `mean`. It may hold the lots and all else as well. `nx h l z y`: lots `l` were drawn, the act came down at `z`, and of the pay `y = z · v + chance` was seen. -/
structure Memory (m : ℕ) (W H : Type*) [MeasurableSpace H] (Y : ℝ) where
  place : H → Vec m
  C : H → Matrix (Fin m × Bool) (Fin m × Bool) ℝ
  mean : H → Vec m
  nx : H → W → Vec m → ℝ → H
  pos : ∀ h, (C h).PosDef
  mplace : Measurable place
  mC : Measurable C
  mmean : Measurable mean
  mnx : ∀ l, Measurable fun p : H × Vec m × ℝ => nx p.1 l p.2.1 p.2.2
  place_nx : ∀ h l z y, place (nx h l z y) = z
  C_nx : ∀ h l z y, C (nx h l z y) = Belief.stepP (Y ^ 2) z (C h)
  mean_nx : ∀ h l z y, mean (nx h l z y) = mean h + (y - z ⬝ᵥ mean h) • Belief.gain (Y ^ 2) (C h) z

/-- The chance of a normal, as `ℝ≥0∞`. -/
noncomputable def nrm (Y c y : ℝ) : ℝ≥0∞ := ENNReal.ofReal (Belief.normal c (Y ^ 2) y)

lemma nrm_one (hY : 0 < Y) (c : ℝ) : ∫⁻ y, nrm Y c y = 1 := by
  obtain ⟨h1, h2⟩ := Belief.normal_integral c (by positivity : 0 < Y ^ 2)
  simp only [nrm]
  rw [← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normal_nonneg _ _ _), h2, ENNReal.ofReal_one]

namespace Memory
variable (M : Memory m W H Y)

/-- What is believed at a record, as a density over the worlds. -/
noncomputable def bel (h : H) (w : Vec m) : ℝ≥0∞ := ENNReal.ofReal (Belief.normalVec (M.C h) (M.mean h) w)

lemma bel_one (h : H) : ∫⁻ w, M.bel h w = 1 := by
  obtain ⟨h1, h2⟩ := Belief.normalVec_integral (M.pos h) (M.mean h)
  simp only [bel]
  rw [← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normalVec_nonneg _ _ _), h2, ENNReal.ofReal_one]

lemma bel_meas (h : H) : Measurable (M.bel h) := (normalVec_cont _ _).measurable.ennreal_ofReal

/-- One act in the world `w`: it is meant for `a` and comes down kicked, the pay is seen, and `f` is what comes after. -/
noncomputable def go (δ : Fin m → ℝ) (f : Vec m → H → ℝ≥0∞) (w : Vec m) (h : H) (l : W) (a : Vec m) : ℝ≥0∞ :=
  mid fun ε => ∫⁻ y, nrm Y (lands δ a ε ⬝ᵥ w) y * f w (M.nx h l (lands δ a ε) y)

/-- What an agent `σ` pays in all over `n` acts in the world `w`, `c` being what an act costs. `σ n h l`: the act with `n` left after it, at the record `h`, by the lots `l`. -/
noncomputable def toll (δ : Fin m → ℝ) (c : ℕ → Vec m → H → Vec m → ℝ≥0∞) (σ : ℕ → H → W → Vec m) : ℕ → Vec m → H → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, w, h => mid fun l => c n w h (σ n h l) + M.go δ (toll δ c σ n) w h l (σ n h l)

variable {δ : Fin m → ℝ} {f g : Vec m → H → ℝ≥0∞} {c d : ℕ → Vec m → H → Vec m → ℝ≥0∞} {σ : ℕ → H → W → Vec m}

lemma nx_meas (l : W) (z : Vec m) (h : H) : Measurable fun y => M.nx h l z y := (M.mnx l).comp (measurable_const.prodMk (measurable_const.prodMk measurable_id))

lemma lands_meas {X : Type*} [MeasurableSpace X] {a : X → Vec m} (ha : Measurable a) (ε) : Measurable fun x => lands δ (a x) ε := by
  refine Measurable.of_eval fun j => ?_
  simp only [lands]; exact ((measurable_pi_apply j).comp ha).add_const _

lemma go_meas (hf : Measurable fun p : Vec m × H => f p.1 p.2) (l : W) {s : H → Vec m} (hs : Measurable s) : Measurable fun p : Vec m × H => M.go δ f p.1 p.2 l (s p.2) := by
  refine mid_meas fun ε => ?_
  have hz : Measurable fun q : (Vec m × H) × ℝ => lands δ (s q.1.2) ε := lands_meas (hs.comp measurable_fst.snd) ε
  refine Measurable.lintegral_prod_right' (f := fun q : (Vec m × H) × ℝ => nrm Y (lands δ (s q.1.2) ε ⬝ᵥ q.1.1) q.2 * f q.1.1 (M.nx q.1.2 l (lands δ (s q.1.2) ε) q.2)) ?_
  refine Measurable.mul (meas_normal (meas_dot hz measurable_fst.fst) measurable_const measurable_snd).ennreal_ofReal ?_
  exact hf.comp (measurable_fst.fst.prodMk ((M.mnx l).comp (measurable_fst.snd.prodMk (hz.prodMk measurable_snd))))

/-- An agent that can be read off the record, and a cost that can. -/
def Plain (c : ℕ → Vec m → H → Vec m → ℝ≥0∞) : Prop := ∀ n, Measurable fun p : (Vec m × H) × Vec m => c n p.1.1 p.1.2 p.2

lemma toll_meas (hc : Plain c) (hσ : ∀ n l, Measurable fun h => σ n h l) (n) : Measurable fun p : Vec m × H => M.toll δ c σ n p.1 p.2 := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    simp only [toll]
    refine mid_meas fun l => ?_
    have h1 : Measurable fun p : Vec m × H => (p, σ n p.2 l) := measurable_id.prodMk ((hσ n l).comp measurable_snd)
    have h2 : Measurable fun p : Vec m × H => c n p.1 p.2 (σ n p.2 l) := Measurable.comp (g := fun q : (Vec m × H) × Vec m => c n q.1.1 q.1.2 q.2) (hc n) h1
    exact h2.add (M.go_meas (δ := δ) (f := M.toll δ c σ n) (s := fun h => σ n h l) ih l (hσ n l))

lemma go_mono {w h l a} (hf : ∀ ε y, f w (M.nx h l (lands δ a ε) y) ≤ g w (M.nx h l (lands δ a ε) y)) : M.go δ f w h l a ≤ M.go δ g w h l a :=
  mid_mono fun ε => lintegral_mono fun y => mul_le_mul_right (hf ε y) _

lemma nrm_meas (c : ℝ) : Measurable (nrm Y c) := (meas_normal measurable_const measurable_const measurable_id).ennreal_ofReal

lemma along_meas (hf : Measurable fun p : Vec m × H => f p.1 p.2) (w h l z) : Measurable fun y => f w (M.nx h l z y) := hf.comp (measurable_const.prodMk (M.nx_meas l z h))

lemma go_add (hf : Measurable fun p : Vec m × H => f p.1 p.2) (w h l a) : M.go δ (fun w h => f w h + g w h) w h l a = M.go δ f w h l a + M.go δ g w h l a := by
  simp only [go, ← mid_add]
  congr 1; funext ε
  have h1 : Measurable fun y => nrm Y (lands δ a ε ⬝ᵥ w) y * f w (M.nx h l (lands δ a ε) y) := (nrm_meas _).mul (M.along_meas hf _ _ _ _)
  rw [← lintegral_add_left h1]
  simp only [mul_add]

lemma go_mul (hf : Measurable fun p : Vec m × H => f p.1 p.2) (e : ℝ≥0∞) (w h l a) : M.go δ (fun w h => e * f w h) w h l a = e * M.go δ f w h l a := by
  simp only [go, ← mid_mul]
  congr 1; funext ε
  have h1 : Measurable fun y => nrm Y (lands δ a ε ⬝ᵥ w) y * f w (M.nx h l (lands δ a ε) y) := (nrm_meas _).mul (M.along_meas hf _ _ _ _)
  rw [← lintegral_const_mul _ h1]
  exact lintegral_congr fun y => by ring

/-- What doesn't hang on the pay seen comes through as it is. -/
lemma go_still (hY : 0 < Y) (w h l a) {F : (Fin m × Bool → Bool) → ℝ≥0∞} (hF : ∀ ε y, f w (M.nx h l (lands δ a ε) y) = F ε) : M.go δ f w h l a = mid F := by
  unfold go
  congr 1; funext ε
  simp only [hF]
  rw [lintegral_mul_const _ (nrm_meas _), nrm_one hY, one_mul]

/-- **The filter is what is believed**: the mean over the worlds of what comes after an act is the mean over what is seen, each by what is then believed. For acts chosen from the record in any way. -/
lemma bayes (hY : 0 < Y) (hf : Measurable fun p : Vec m × H => f p.1 p.2) (h l z) :
    ∫⁻ w, M.bel h w * ∫⁻ y, nrm Y (z ⬝ᵥ w) y * f w (M.nx h l z y) = ∫⁻ y, ENNReal.ofReal (Belief.normal (z ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) z) y) * ∫⁻ w, M.bel (M.nx h l z y) w * f w (M.nx h l z y) := by
  have hY2 : 0 < Y ^ 2 := by positivity
  have key : ∀ w y, M.bel h w * nrm Y (z ⬝ᵥ w) y = ENNReal.ofReal (Belief.normal (z ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) z) y) * M.bel (M.nx h l z y) w := fun w y => by
    simp only [bel, nrm, M.C_nx, M.mean_nx]
    rw [← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), ← ENNReal.ofReal_mul (normal_nonneg _ _ _), Belief.normal_step hY2 (M.pos h)]
  have m1 : Measurable fun q : Vec m × ℝ => nrm Y (z ⬝ᵥ q.1) q.2 := (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal
  have m2 : Measurable fun q : Vec m × ℝ => f q.1 (M.nx h l z q.2) := hf.comp (measurable_fst.prodMk ((M.nx_meas l z h).comp measurable_snd))
  have m3 : ∀ h, Measurable fun w => f w h := fun h => hf.comp (measurable_id.prodMk measurable_const)
  calc _ = ∫⁻ w, ∫⁻ y, M.bel h w * (nrm Y (z ⬝ᵥ w) y * f w (M.nx h l z y)) := lintegral_congr fun w => (lintegral_const_mul _ ((nrm_meas _).mul (M.along_meas hf _ _ _ _))).symm
    _ = ∫⁻ y, ∫⁻ w, M.bel h w * (nrm Y (z ⬝ᵥ w) y * f w (M.nx h l z y)) := lintegral_lintegral_swap (((M.bel_meas h).comp measurable_fst).mul (m1.mul m2)).aemeasurable
    _ = _ := lintegral_congr fun y => by
      have h1 : Measurable fun w => M.bel (M.nx h l z y) w * f w (M.nx h l z y) := (M.bel_meas _).mul (m3 _)
      rw [← lintegral_const_mul _ h1]
      exact lintegral_congr fun w => by rw [← mul_assoc, key, mul_assoc]

/-- So what is no more in the mean by every later belief is no more now. -/
lemma onward (hY : 0 < Y) (hf : Measurable fun p : Vec m × H => f p.1 p.2) (hg : Measurable fun p : Vec m × H => g p.1 p.2) (h l a)
    (hfg : ∀ ε y, ∫⁻ w, M.bel (M.nx h l (lands δ a ε) y) w * f w (M.nx h l (lands δ a ε) y) ≤ ∫⁻ w, M.bel (M.nx h l (lands δ a ε) y) w * g w (M.nx h l (lands δ a ε) y)) :
    ∫⁻ w, M.bel h w * M.go δ f w h l a ≤ ∫⁻ w, M.bel h w * M.go δ g w h l a := by
  have e : ∀ {f : Vec m → H → ℝ≥0∞}, (Measurable fun p : Vec m × H => f p.1 p.2) → ∫⁻ w, M.bel h w * M.go δ f w h l a = mid fun ε => ∫⁻ y, ENNReal.ofReal (Belief.normal (lands δ a ε ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) (lands δ a ε)) y) * ∫⁻ w, M.bel (M.nx h l (lands δ a ε) y) w * f w (M.nx h l (lands δ a ε) y) := fun {f} hf => by
    simp only [go, ← mid_mul, ← M.bayes hY hf]
    refine mid_int _ fun ε => (M.bel_meas h).mul ?_
    have hz : Measurable fun q : Vec m × ℝ => lands δ a ε := measurable_const
    refine Measurable.lintegral_prod_right' (f := fun q : Vec m × ℝ => nrm Y (lands δ a ε ⬝ᵥ q.1) q.2 * f q.1 (M.nx h l (lands δ a ε) q.2)) ?_
    exact (meas_normal (meas_dot hz measurable_fst) measurable_const measurable_snd).ennreal_ofReal.mul (hf.comp (measurable_fst.prodMk ((M.nx_meas l _ h).comp measurable_snd)))
  rw [e hf, e hg]
  exact mid_mono fun ε => lintegral_mono fun y => mul_le_mul_right (hfg ε y) _

lemma go_meas' (hf : Measurable fun p : Vec m × H => f p.1 p.2) (h : H) (l : W) (a : Vec m) : Measurable fun w : Vec m => M.go δ f w h l a := by
  have h1 : Measurable fun w : Vec m => (w, h) := measurable_id.prodMk measurable_const
  have h0 : Measurable fun _ : H => a := measurable_const
  have h2 := M.go_meas (δ := δ) (f := f) (s := fun _ => a) hf l h0
  have h3 := h2.comp h1
  simpa only [Function.comp_def] using h3

lemma cost_meas (hc : Plain c) (n) (h : H) (a : Vec m) : Measurable fun w => c n w h a := by
  have h1 : Measurable fun w : Vec m => ((w, h), a) := (measurable_id.prodMk measurable_const).prodMk measurable_const
  exact Measurable.comp (g := fun q : (Vec m × H) × Vec m => c n q.1.1 q.1.2 q.2) (hc n) h1

lemma toll_mean (hc : Plain c) (hσ : ∀ n l, Measurable fun h => σ n h l) (n h) : ∫⁻ w, M.bel h w * M.toll δ c σ (n + 1) w h = mid fun l => (∫⁻ w, M.bel h w * c n w h (σ n h l)) + ∫⁻ w, M.bel h w * M.go δ (M.toll δ c σ n) w h l (σ n h l) := by
  have m1 : ∀ l, Measurable fun w => M.bel h w * c n w h (σ n h l) := fun l => (M.bel_meas h).mul (cost_meas hc _ _ _)
  have m2 : ∀ l, Measurable fun w => M.bel h w * M.go δ (M.toll δ c σ n) w h l (σ n h l) := fun l => (M.bel_meas h).mul (M.go_meas' (M.toll_meas hc hσ n) _ _ _)
  simp only [toll, ← mid_mul, mul_add]
  have m3 : ∀ l, Measurable fun w => M.bel h w * c n w h (σ n h l) + M.bel h w * M.go δ (M.toll δ c σ n) w h l (σ n h l) := fun l => (m1 l).add (m2 l)
  rw [mid_int _ m3]
  congr 1; funext l
  exact lintegral_add_left (m1 l) _

/-- **Costs that are no more act by act, each by what is then believed, are no more over the life**, for any agent. -/
theorem no_more (hY : 0 < Y) (hc : Plain c) (hd : Plain d) (hσ : ∀ n l, Measurable fun h => σ n h l)
    (hcd : ∀ n h a, ∫⁻ w, M.bel h w * c n w h a ≤ ∫⁻ w, M.bel h w * d n w h a) (n) : ∀ h, ∫⁻ w, M.bel h w * M.toll δ c σ n w h ≤ ∫⁻ w, M.bel h w * M.toll δ d σ n w h := by
  induction n with
  | zero => exact fun _ => le_rfl
  | succ n ih =>
    intro h
    rw [M.toll_mean hc hσ, M.toll_mean hd hσ]
    exact mid_mono fun l => add_le_add (hcd n h _) (M.onward hY (M.toll_meas hc hσ n) (M.toll_meas hd hσ n) h l _ fun ε y => ih _)


/-! ### What the belief has of the squares -/

/-- A square seen through a normal chance. -/
lemma nrm_square {v : ℝ} (hv : 0 < v) (c b : ℝ) : ∫⁻ y, ENNReal.ofReal (Belief.normal c v y) * ENNReal.ofReal ((y - b) ^ 2) = ENNReal.ofReal ((c - b) ^ 2) + ENNReal.ofReal v := by
  have hV0 : v.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hv).ne'
  have hL : MemLp (fun u : ℝ => u) 2 (ProbabilityTheory.gaussianReal c v.toNNReal) := ProbabilityTheory.memLp_id_gaussianReal 2
  have i1 : Integrable (fun u : ℝ => (u - b) ^ 2) (ProbabilityTheory.gaussianReal c v.toNNReal) := (hL.sub (memLp_const b)).integrable_sq
  have e1 : ∫ u, (u - b) ^ 2 ∂ProbabilityTheory.gaussianReal c v.toNNReal = (c - b) ^ 2 + v := by
    have h := ProbabilityTheory.variance_eq_sub (μ := ProbabilityTheory.gaussianReal c v.toNNReal) (X := fun u : ℝ => u - b) (hL.sub (memLp_const b))
    rw [ProbabilityTheory.variance_sub_const hL.aestronglyMeasurable, ProbabilityTheory.variance_fun_id_gaussianReal, Real.coe_toNNReal _ hv.le, integral_sub (hL.integrable (by norm_num)) (integrable_const _), ProbabilityTheory.integral_id_gaussianReal] at h
    simp only [Pi.pow_apply, integral_const, probReal_univ, one_smul] at h
    linarith
  rw [← ENNReal.ofReal_add (sq_nonneg _) hv.le, ← e1, ofReal_integral_eq_lintegral_ofReal i1 (Filter.Eventually.of_forall fun _ => sq_nonneg _), ProbabilityTheory.gaussianReal_of_var_ne_zero _ hV0,
    lintegral_withDensity_eq_lintegral_mul _ (ProbabilityTheory.measurable_gaussianPDF _ _) (by fun_prop)]
  refine lintegral_congr fun y => ?_
  rw [Pi.mul_apply, ProbabilityTheory.gaussianPDF, normal_eq c hv]

/-- **What the mean has wrong is what the filter says**, in the mean by the belief. -/
lemma square (hY : 0 < Y) (h : H) (x : Vec m) (b : ℝ) : ∫⁻ w, M.bel h w * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) = ENNReal.ofReal ((x ⬝ᵥ M.mean h - b) ^ 2 + x ⬝ᵥ M.C h *ᵥ x) := by
  have hY2 : 0 < Y ^ 2 := by positivity
  have hs := Belief.spread_pos (φ := x) hY2 (M.pos h)
  have h0 := form_nonneg (M.pos h) x
  have mb : Measurable fun q : Vec m × ℝ => M.bel h q.1 * (nrm Y (x ⬝ᵥ q.1) q.2 * ENNReal.ofReal ((q.2 - b) ^ 2)) := by
    have m1 : Measurable fun q : Vec m × ℝ => nrm Y (x ⬝ᵥ q.1) q.2 := (meas_normal (meas_dot measurable_const measurable_fst) measurable_const measurable_snd).ennreal_ofReal
    have m2 : Measurable fun q : Vec m × ℝ => ENNReal.ofReal ((q.2 - b) ^ 2) := ((measurable_snd.sub_const b).pow_const 2).ennreal_ofReal
    exact ((M.bel_meas h).comp measurable_fst).mul (m1.mul m2)
  have hn : ∀ w : Vec m, Measurable fun y => nrm Y (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2) := fun w => (nrm_meas _).mul ((measurable_id.sub_const b).pow_const 2).ennreal_ofReal
  have key : (∫⁻ w, M.bel h w * ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2)) + ENNReal.ofReal (Y ^ 2) = ENNReal.ofReal ((x ⬝ᵥ M.mean h - b) ^ 2 + x ⬝ᵥ M.C h *ᵥ x) + ENNReal.ofReal (Y ^ 2) := by
    calc _ = ∫⁻ w, M.bel h w * (ENNReal.ofReal ((x ⬝ᵥ w - b) ^ 2) + ENNReal.ofReal (Y ^ 2)) := by
          simp only [mul_add]
          rw [lintegral_add_right _ ((M.bel_meas h).mul_const _), lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
      _ = ∫⁻ w, ∫⁻ y, M.bel h w * (nrm Y (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2)) := lintegral_congr fun w => by
          rw [lintegral_const_mul _ (hn w), ← nrm_square hY2]; rfl
      _ = ∫⁻ y, ∫⁻ w, M.bel h w * (nrm Y (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2)) := lintegral_lintegral_swap mb.aemeasurable
      _ = ∫⁻ y, ENNReal.ofReal (Belief.normal (x ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) x) y) * ENNReal.ofReal ((y - b) ^ 2) := lintegral_congr fun y => by
          have hP1 := Belief.stepP_posDef (φ := x) hY2 (M.pos h)
          have e : ∀ w, M.bel h w * (nrm Y (x ⬝ᵥ w) y * ENNReal.ofReal ((y - b) ^ 2)) = ENNReal.ofReal (Belief.normalVec (Belief.stepP (Y ^ 2) x (M.C h)) (M.mean h + (y - x ⬝ᵥ M.mean h) • Belief.gain (Y ^ 2) (M.C h) x) w) * (ENNReal.ofReal (Belief.normal (x ⬝ᵥ M.mean h) (Belief.spread (Y ^ 2) (M.C h) x) y) * ENNReal.ofReal ((y - b) ^ 2)) := fun w => by
            rw [← mul_assoc, ← mul_assoc, bel, nrm, ← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), Belief.normal_step hY2 (M.pos h), mul_comm (Belief.normal _ _ _), ENNReal.ofReal_mul (normalVec_nonneg _ _ _)]
          obtain ⟨h1, h2⟩ := Belief.normalVec_integral hP1 (M.mean h + (y - x ⬝ᵥ M.mean h) • Belief.gain (Y ^ 2) (M.C h) x)
          simp only [e]
          rw [lintegral_mul_const _ (normalVec_cont _ _).measurable.ennreal_ofReal, ← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normalVec_nonneg _ _ _), h2, ENNReal.ofReal_one, one_mul]
      _ = _ := by
          rw [nrm_square hs, ← ENNReal.ofReal_add (sq_nonneg _) hs.le, ← ENNReal.ofReal_add (by positivity) hY2.le]
          congr 1; unfold Belief.spread; ring
  exact (ENNReal.add_left_inj ENNReal.ofReal_ne_top).1 key

end Memory

/-! ### Coverage counted ahead -/

section Look
variable {k : Type*} [Fintype k] [DecidableEq k] {C A : Matrix k k ℝ} {E X : k → ℝ} {v : ℝ}

/-- What would be left unknown of `C` if every direction were told `E` more, for each by itself. -/
noncomputable def look (C : Matrix k k ℝ) (E : k → ℝ) : Matrix k k ℝ := (C⁻¹ + diagonal E)⁻¹

lemma look_pos (hC : C.PosDef) (hE : ∀ j, 0 ≤ E j) : (look C E).PosDef := (hC.inv.add_posSemidef (posSemidef_diagonal_iff.2 hE)).inv

lemma look_inv (hC : C.PosDef) (hE : ∀ j, 0 ≤ E j) : (look C E)⁻¹ = C⁻¹ + diagonal E :=
  nonsing_inv_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 (hC.inv.add_posSemidef (posSemidef_diagonal_iff.2 hE)).isUnit)

lemma same_inv {A B : Matrix k k ℝ} (hA : A.PosDef) (hB : B.PosDef) (h : A⁻¹ = B⁻¹) : A = B := by
  rw [← nonsing_inv_nonsing_inv A ((Matrix.isUnit_iff_isUnit_det _).1 hA.isUnit), h, nonsing_inv_nonsing_inv B ((Matrix.isUnit_iff_isUnit_det _).1 hB.isUnit)]

lemma look_zero (hC : C.PosDef) : look C 0 = C := by
  rw [look, show diagonal (0 : k → ℝ) = 0 from diagonal_zero, add_zero, nonsing_inv_nonsing_inv C ((Matrix.isUnit_iff_isUnit_det _).1 hC.isUnit)]

lemma look_look (hC : C.PosDef) (hE : ∀ j, 0 ≤ E j) : look (look C E) X = look C (fun j => E j + X j) := by
  rw [look, look_inv hC hE, look, add_assoc, diagonal_add]

lemma look_step (hv : 0 < v) (hC : C.PosDef) (hE : ∀ j, 0 ≤ E j) (z : k → ℝ) : look (Belief.stepP v z C) E = Belief.stepP v z (look C E) := by
  have h1 := Belief.stepP_posDef (φ := z) hv hC
  refine same_inv (look_pos h1 hE) (Belief.stepP_posDef hv (look_pos hC hE)) ?_
  rw [look_inv h1 hE, Belief.stepP_inv hv hC, Belief.stepP_inv hv (look_pos hC hE), look_inv hC hE]; abel

lemma diag_form (E x : k → ℝ) : x ⬝ᵥ diagonal E *ᵥ x = ∑ j, E j * x j ^ 2 := by
  rw [dotProduct]; exact sum_congr rfl fun j _ => by rw [mulVec_diagonal]; ring

lemma undo (hC : C.PosDef) (x : k → ℝ) : C⁻¹ *ᵥ (C *ᵥ x) = x ∧ C *ᵥ (C⁻¹ *ᵥ x) = x := by
  have hu := (Matrix.isUnit_iff_isUnit_det _).1 hC.isUnit
  constructor
  · rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  · rw [mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]

/-- To be told more never hurts, -/
lemma look_le (hC : C.PosDef) (hE : ∀ j, 0 ≤ E j) (x : k → ℝ) : x ⬝ᵥ look C E *ᵥ x ≤ x ⬝ᵥ C *ᵥ x := by
  have hL := look_pos hC hE
  set y := look C E *ᵥ x with hy
  have h1 : (C⁻¹ + diagonal E) *ᵥ y = x := by rw [← look_inv hC hE, (undo hL x).1]
  have h2 := form_nonneg hC (x - C⁻¹ *ᵥ y)
  have h3 : 0 ≤ y ⬝ᵥ diagonal E *ᵥ y := by rw [diag_form]; exact sum_nonneg fun j _ => mul_nonneg (hE j) (sq_nonneg _)
  have h4 : y ⬝ᵥ x = y ⬝ᵥ C⁻¹ *ᵥ y + y ⬝ᵥ diagonal E *ᵥ y := by rw [← dotProduct_add, ← add_mulVec, h1]
  have h5 : (C⁻¹ *ᵥ y) ⬝ᵥ C *ᵥ x = y ⬝ᵥ x := by rw [symm_form hC, (undo hC y).2, dotProduct_comm]
  rw [mulVec_sub, (undo hC y).2, sub_dotProduct, dotProduct_sub, dotProduct_sub, h5, dotProduct_comm (C⁻¹ *ᵥ y) y, dotProduct_comm x y] at h2
  rw [dotProduct_comm x y]; linarith

/-- and saves no more than the slope says. -/
lemma look_ge (hA : A.PosDef) (hX : ∀ j, 0 ≤ X j) (x : k → ℝ) : x ⬝ᵥ A *ᵥ x - ∑ j, X j * (A *ᵥ x) j ^ 2 ≤ x ⬝ᵥ look A X *ᵥ x := by
  have hL := look_pos hA hX
  set y := look A X *ᵥ x with hy
  set a := A *ᵥ x with ha
  have hM : (A⁻¹ + diagonal X).PosDef := hA.inv.add_posSemidef (posSemidef_diagonal_iff.2 hX)
  have h1 : (A⁻¹ + diagonal X) *ᵥ y = x := by rw [← look_inv hA hX, (undo hL x).1]
  have h2 := form_nonneg hM (a - y)
  have h3 : (A⁻¹ + diagonal X) *ᵥ a = x + diagonal X *ᵥ a := by rw [add_mulVec, ha, (undo hA x).1]
  have h4 := diag_form X a
  have h5 := symm_form hM a y
  rw [mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, h1, h5, h1, h3, dotProduct_add, h4, dotProduct_comm a x, dotProduct_comm y x] at h2
  linarith

lemma entry (A : Matrix k k ℝ) (j : k) : A j j = Pi.single j 1 ⬝ᵥ A *ᵥ Pi.single j 1 := by simp

lemma diag_nn (hA : A.PosDef) (j : k) : 0 ≤ A j j := by rw [entry A j]; exact form_nonneg hA _

lemma toss_sq (a : ℝ) (w : k → ℝ) : toss (fun ε => (a + ∑ j, w j * sgn (ε j)) ^ 2) = a ^ 2 + ∑ j, w j ^ 2 := by
  have : ∀ ε : k → Bool, (a + ∑ l, w l * sgn (ε l)) ^ 2 = a ^ 2 + (2 * a * ∑ l, w l * sgn (ε l) + ∑ i, ∑ l, w i * w l * (sgn (ε i) * sgn (ε l))) := fun ε => by
    rw [add_sq, sq (∑ l, w l * sgn (ε l)), sum_mul_sum, add_assoc]
    congr 2; exact sum_congr rfl fun i _ => sum_congr rfl fun l _ => by ring
  simp only [this]
  rw [toss_add, toss_const, toss_add, toss_mul, toss_sum]
  simp only [toss_sum, toss_mul, toss_sgn, toss_two]
  simp [sq]

/-- What a place within reach leaves unknown, by itself. -/
lemma step_leaves (hv : 0 < v) (hA : A.PosDef) {z : k → ℝ} (hz : z ⬝ᵥ A *ᵥ z ≤ v) (x : k → ℝ) : x ⬝ᵥ Belief.stepP v z A *ᵥ x ≤ x ⬝ᵥ A *ᵥ x - (z ⬝ᵥ A *ᵥ x) ^ 2 / (2 * v) := by
  rw [Account.step_form hA]
  have h0 := form_nonneg hA z
  have : (z ⬝ᵥ A *ᵥ x) ^ 2 / (2 * v) ≤ (v + z ⬝ᵥ A *ᵥ z)⁻¹ * (z ⬝ᵥ A *ᵥ x) ^ 2 := by
    rw [div_eq_inv_mul]; exact mul_le_mul_of_nonneg_right (inv_anti₀ (by linarith) (by linarith)) (sq_nonneg _)
  linarith
end Look

/-- The strays of an act, as the lots say: `√b` to either side. -/
noncomputable def aside (b : Vec m) (η : Fin m × Bool → Bool) : Vec m := fun j => √(b j) * sgn (η j)

lemma aside_sq {b : Vec m} (hb : ∀ j, 0 ≤ b j) (η j) : aside b η j ^ 2 = b j := by
  unfold aside; rw [mul_pow, sq (sgn _), sgn_sq, mul_one, Real.sq_sqrt (hb j)]

/-- **Places that go to either side of any mean tell of each direction at least half of what they would by themselves**, whatever has been told, and the mean's own place never takes from it. -/
theorem told_apart (hY : 0 < Y) {δ : Fin m → ℝ} {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ} (hC : C.PosDef) {E : Vec m} (hE : ∀ j, 0 ≤ E j) {p b : Vec m} (hb : ∀ j, 0 ≤ b j)
    (hz : ∀ η ε, lands δ (p + aside b η) ε ⬝ᵥ C *ᵥ lands δ (p + aside b η) ε ≤ Y ^ 2) (j) :
    toss (fun η => toss fun ε => look (Belief.stepP (Y ^ 2) (lands δ (p + aside b η) ε) C) E j j) ≤ look C (fun j => E j + (δ j.1 ^ 2 + b j) / (2 * Y ^ 2)) j j := by
  have hY2 : 0 < Y ^ 2 := by positivity
  set A := look C E with hA'
  have hA : A.PosDef := look_pos hC hE
  set x : Vec m := Pi.single j 1 with hx
  set u := A *ᵥ x with hu
  have h1 : ∀ η ε, look (Belief.stepP (Y ^ 2) (lands δ (p + aside b η) ε) C) E j j ≤ x ⬝ᵥ A *ᵥ x + -(1 / (2 * Y ^ 2)) * (lands δ (p + aside b η) ε ⬝ᵥ u) ^ 2 := fun η ε => by
    rw [look_step hY2 hC hE, entry (Belief.stepP (Y ^ 2) (lands δ (p + aside b η) ε) (look C E)) j]
    refine (step_leaves hY2 hA ((look_le hC hE _).trans (hz η ε)) x).trans_eq ?_
    ring
  have h2 : ∀ η, toss (fun ε => (lands δ (p + aside b η) ε ⬝ᵥ u) ^ 2) = (p ⬝ᵥ u + ∑ i, (√(b i) * u i) * sgn (η i)) ^ 2 + ∑ i, (δ i.1 * u i) ^ 2 := fun η => by
    rw [← toss_sq]
    congr 1; funext ε; congr 1
    simp only [dotProduct, lands, aside, Pi.add_apply, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  have h3 : toss (fun η => toss fun ε => (lands δ (p + aside b η) ε ⬝ᵥ u) ^ 2) = (p ⬝ᵥ u) ^ 2 + ∑ i, (δ i.1 ^ 2 + b i) * u i ^ 2 := by
    simp only [h2]
    rw [toss_add, toss_sq, toss_const, add_assoc, ← sum_add_distrib]
    congr 1; exact sum_congr rfl fun i _ => by rw [mul_pow, Real.sq_sqrt (hb i)]; ring
  calc _ ≤ toss (fun η => toss fun ε => x ⬝ᵥ A *ᵥ x + -(1 / (2 * Y ^ 2)) * (lands δ (p + aside b η) ε ⬝ᵥ u) ^ 2) := toss_le fun η => toss_le fun ε => h1 η ε
    _ = x ⬝ᵥ A *ᵥ x - 1 / (2 * Y ^ 2) * ((p ⬝ᵥ u) ^ 2 + ∑ i, (δ i.1 ^ 2 + b i) * u i ^ 2) := by
      simp only [toss_add, toss_const, toss_mul, h3]; ring
    _ ≤ x ⬝ᵥ A *ᵥ x - ∑ i, (δ i.1 ^ 2 + b i) / (2 * Y ^ 2) * u i ^ 2 := by
      have e : ∑ i, (δ i.1 ^ 2 + b i) / (2 * Y ^ 2) * u i ^ 2 = 1 / (2 * Y ^ 2) * ∑ i, (δ i.1 ^ 2 + b i) * u i ^ 2 := by rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
      have : 0 ≤ 1 / (2 * Y ^ 2) * (p ⬝ᵥ u) ^ 2 := by positivity
      rw [e, mul_add]; linarith
    _ ≤ _ := by
      have h5 := look_ge hA (X := fun i => (δ i.1 ^ 2 + b i) / (2 * Y ^ 2)) (fun i => by have := hb i; positivity) x
      rw [hA', look_look hC hE, ← hA'] at h5
      rw [entry (look C _)]; exact h5

/-! ### The plan, and the agent -/

section Agent
variable {D : Law m} {s δ : Fin m → ℝ}

/-- **What a plan would lose by the belief**, no pay foreseen: `J j` acts more go to either side in direction `j`, and then none. What the kicks will show anyhow is counted ahead, so asking is only worth what living wouldn't show. -/
noncomputable def plan (D : Law m) (s δ : Fin m → ℝ) (Y : ℝ) : ℕ → (Fin m × Bool → ℕ) → Vec m → Matrix (Fin m × Bool) (Fin m × Bool) ℝ → ℝ
  | 0, _, _, _ => 0
  | n + 1, J, E, C => ∑ j, (2 * D.toil j.1 n * (if 0 < J j then s j.1 else 0) + D.cares j.1 n * look C E j j) +
      plan D s δ Y n (fun j => J j - 1) (fun j => E j + (δ j.1 ^ 2 + if 0 < J j then s j.1 else 0) / (2 * Y ^ 2)) C

/-- A plan loses no more than it foresees by an act that keeps to it. -/
lemma plan_told (hY : 0 < Y) (hs : ∀ i, 0 ≤ s i) {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ} (hC : C.PosDef) {p b : Vec m} (hb : ∀ j, 0 ≤ b j)
    (hz : ∀ η ε, lands δ (p + aside b η) ε ⬝ᵥ C *ᵥ lands δ (p + aside b η) ε ≤ Y ^ 2) : ∀ n J {E : Vec m}, (∀ j, 0 ≤ E j) →
    toss (fun η => toss fun ε => plan D s δ Y n J E (Belief.stepP (Y ^ 2) (lands δ (p + aside b η) ε) C)) ≤ plan D s δ Y n J (fun j => E j + (δ j.1 ^ 2 + b j) / (2 * Y ^ 2)) C
  | 0, _, _, _ => by simp [plan, toss_const]
  | n + 1, J, E, hE => by
    have hE' : ∀ j : Fin m × Bool, 0 ≤ E j + (δ j.1 ^ 2 + if 0 < J j then s j.1 else 0) / (2 * Y ^ 2) := fun j => by
      have := hE j; have := hs j.1
      have : (0:ℝ) ≤ if 0 < J j then s j.1 else 0 := by split_ifs <;> simp [*]
      positivity
    have h1 := plan_told hY hs hC hb hz n (fun j => J j - 1) hE'
    simp only [plan, toss_add, toss_sum, toss_mul, toss_const]
    refine add_le_add (sum_le_sum fun j _ => add_le_add_right (mul_le_mul_of_nonneg_left (told_apart hY hC hE hb hz j) (D.cares_nonneg _ _)) _) (h1.trans_eq ?_)
    congr 1; funext j; ring

/-- What certainty would yet lose, with the best plan of at most `N` strays a direction. -/
noncomputable def yet (D : Law m) (s δ : Fin m → ℝ) (Y : ℝ) (N n : ℕ) (C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ) : ℝ :=
  univ.inf' univ_nonempty fun J : Fin m × Bool → Fin (N + 1) => plan D s δ Y n (fun j => J j) 0 C

/-- A number held within `± R`. -/
noncomputable def clip (R x : ℝ) : ℝ := max (-R) (min R x)

lemma clip_in {R : ℝ} (hR : 0 ≤ R) (x : ℝ) : |clip R x| ≤ R := abs_le.2 ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

/-- Certainty's error by a mean held within bounds: no more is lost than the truth lies outside. -/
lemma clip_square {R : ℝ} (hR : 0 ≤ R) (w c : ℝ) : (w - clip R c) ^ 2 ≤ (w - clip R w) ^ 2 + (w - c) ^ 2 := by
  unfold clip
  rcases le_total R c with h | h <;> rcases le_total R w with h' | h' <;> rcases le_total (-R) c with h1 | h1 <;> rcases le_total (-R) w with h2 | h2 <;>
    simp only [min_eq_left, min_eq_right, max_eq_left, max_eq_right, h, h', h1, h2, max_eq_right (by linarith : -R ≤ R)] <;> nlinarith

/-- The strays an act may choose from. -/
noncomputable def stray (s : Fin m → ℝ) (e : Fin m × Bool → SignType) : Vec m := fun j => √(s j.1) * ((e j : SignType) : ℝ)

/-- Where certainty goes. -/
noncomputable def aim (M : Memory m W H Y) (D : Law m) (R : Fin m → ℝ) (n : ℕ) (h : H) : Vec m := D.best n (M.place h) fun j => clip (R j.1) (M.mean h j)

/-- **The one objective**: what the stray costs, and what is yet lost by the filter after it, the whole place counted: mean, stray and kick. -/
noncomputable def ask (M : Memory m W H Y) (D : Law m) (s δ R : Fin m → ℝ) (N n : ℕ) (h : H) (e : Fin m × Bool → SignType) : ℝ :=
  2 * ∑ j, D.toil j.1 n * stray s e j ^ 2 + toss fun ε => yet D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + stray s e) ε) (M.C h))

/-- The least of finitely many can be told from the record. -/
lemma least_ex {X ι : Type*} [MeasurableSpace X] [Fintype ι] [Nonempty ι] {φ : X → ι → ℝ} (h : ∀ i, Measurable fun x => φ x i) :
    ∃ g : X → ι, (∀ V : ι → ℝ, Measurable fun x => V (g x)) ∧ ∀ x i, φ x (g x) ≤ φ x i := by
  classical
  have key : ∀ S : Finset ι, S.Nonempty → ∃ g : X → ι, (∀ V : ι → ℝ, Measurable fun x => V (g x)) ∧ (Measurable fun x => φ x (g x)) ∧ ∀ x, ∀ i ∈ S, φ x (g x) ≤ φ x i := by
    intro S hS
    induction hS using Finset.Nonempty.cons_induction with
    | singleton a => exact ⟨fun _ => a, fun _ => measurable_const, h a, fun x i hi => by rw [mem_singleton.1 hi]⟩
    | cons a S ha hS ih =>
      obtain ⟨g, h1, h2, h3⟩ := ih
      have hm : MeasurableSet {x | φ x a ≤ φ x (g x)} := measurableSet_le (h a) h2
      refine ⟨fun x => if φ x a ≤ φ x (g x) then a else g x, fun V => ?_, ?_, fun x i hi => ?_⟩
      · simp only [apply_ite V]; exact Measurable.ite hm measurable_const (h1 V)
      · have : (fun x => φ x (if φ x a ≤ φ x (g x) then a else g x)) = fun x => if φ x a ≤ φ x (g x) then φ x a else φ x (g x) := by funext x; split_ifs <;> rfl
        rw [this]; exact Measurable.ite hm (h a) h2
      · beta_reduce
        rcases mem_cons.1 hi with rfl | hi
        · split_ifs with hh
          · exact le_rfl
          · exact (not_le.1 hh).le
        · split_ifs with hh
          · exact hh.trans (h3 x i hi)
          · exact h3 x i hi
  obtain ⟨g, h1, -, h3⟩ := key univ univ_nonempty
  exact ⟨g, h1, fun x i => h3 x i (mem_univ i)⟩

open Classical in
/-- One of them. -/
noncomputable def least {X ι : Type*} [MeasurableSpace X] [Fintype ι] [Nonempty ι] (φ : X → ι → ℝ) : X → ι :=
  if h : ∀ i, Measurable fun x => φ x i then (least_ex h).choose else fun _ => Classical.arbitrary ι

/-- **The agent with its full belief.** It goes where its mean, held within `R`, says is best, and to a side where that is worth its price. It draws no lots and has no width. -/
noncomputable def full (M : Memory m W H Y) (D : Law m) (s δ R : Fin m → ℝ) (N : ℕ) : ℕ → H → W → Vec m := fun n h _ => aim M D R n h + stray s (least (ask M D s δ R N n) h)

/-! ### It can be told from the record -/

lemma stepP_meas {X : Type*} [MeasurableSpace X] {v : ℝ} {z : X → Vec m} {C : X → Matrix (Fin m × Bool) (Fin m × Bool) ℝ} (hz : Measurable z) (hC : Measurable C) : Measurable fun x => Belief.stepP v (z x) (C x) :=
  meas_kda (fun i => meas_gain v hC hz i) hz measurable_const hC

lemma plan_meas (J : Fin m × Bool → ℕ) (n) : ∀ E : Vec m, Measurable fun C => plan D s δ Y n J E C := by
  induction n generalizing J with
  | zero => exact fun _ => measurable_const
  | succ n ih =>
    intro E
    simp only [plan]
    refine Measurable.add (Finset.measurable_sum _ fun j _ => ?_) (ih _ _)
    have h1 : Measurable fun C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ => look C E := meas_inv ((meas_inv measurable_id).add_const _)
    exact ((meas_entry h1 j j).const_mul _).const_add _

lemma yet_meas (N n) : Measurable fun C => yet D s δ Y N n C := by
  unfold yet
  have : (fun C => univ.inf' univ_nonempty fun J : Fin m × Bool → Fin (N + 1) => plan D s δ Y n (fun j => J j) 0 C) = univ.inf' univ_nonempty fun (J : Fin m × Bool → Fin (N + 1)) C => plan D s δ Y n (fun j => J j) 0 C := by
    funext C; rw [Finset.inf'_apply]
  rw [this]
  exact Finset.inf'_induction _ _ (fun _ hf _ hg => hf.inf hg) fun J _ => plan_meas _ _ _

lemma best_meas {X : Type*} [MeasurableSpace X] (n) {x v : X → Vec m} (hx : Measurable x) (hv : Measurable v) : Measurable fun q => D.best n (x q) (v q) := by
  refine Measurable.of_eval fun j => ?_
  simp only [Law.best]
  exact ((((measurable_pi_apply j).comp hv).const_mul _).add (((measurable_pi_apply j).comp hx).const_mul _)).div_const _

variable (M : Memory m W H Y) {R : Fin m → ℝ}

lemma aim_meas (n) : Measurable (aim M D R n) := by
  refine best_meas n M.mplace (Measurable.of_eval fun j => ?_)
  exact measurable_const.max (measurable_const.min ((measurable_pi_apply j).comp M.mmean))

lemma ask_meas (N n e) : Measurable fun h => ask M D s δ R N n h e := by
  unfold ask toss
  refine (Finset.measurable_sum _ fun ε _ => Measurable.const_mul ((yet_meas N n).comp (stepP_meas (Memory.lands_meas ((aim_meas M n).add_const _) ε) M.mC)) _).const_add _

lemma full_ok (N n) : (∀ l, Measurable fun h => full M D s δ R N n h l) ∧ ∀ h e, ask M D s δ R N n h (least (ask M D s δ R N n) h) ≤ ask M D s δ R N n h e := by
  have e1 : least (ask M D s δ R N n) = (least_ex (ask_meas M (D := D) (s := s) (δ := δ) (R := R) N n)).choose := dite_eq_left (ask_meas M N n)
  have h1 := (least_ex (ask_meas M (D := D) (s := s) (δ := δ) (R := R) N n)).choose_spec
  rw [← e1] at h1
  refine ⟨fun l => (aim_meas M n).add (Measurable.of_eval fun j => h1.1 fun e => stray s e j), h1.2⟩

/-! ### What an agent lacks -/

/-- What an act lacks in circle `i` in the world `w` beside who is told `w`: by `Law.lack` the pay and what is yet to come by the told critic, together, fall short by just this, summed over the circles. -/
noncomputable def lacks (M : Memory m W H Y) (D : Law m) (i : Fin m) (n : ℕ) (w : Vec m) (h : H) (a : Vec m) : ℝ≥0∞ := ∑ c : Bool, ENNReal.ofReal (D.toil i n * (a (i, c) - D.best n (M.place h) w (i, c)) ^ 2)

lemma one_lacks (hY : 0 < Y) (n h) (a : Vec m) (j : Fin m × Bool) : ∫⁻ w, M.bel h w * ENNReal.ofReal (D.toil j.1 n * (a j - D.best n (M.place h) w j) ^ 2) = ENNReal.ofReal (D.toil j.1 n * (a j - D.best n (M.place h) (M.mean h) j) ^ 2 + D.cares j.1 n * M.C h j j) := by
  have hT := D.den_pos j.1 n
  have ht := D.toil_nonneg j.1 n
  set T := D.q j.1 + D.stay j.1 n + D.ρ j.1 with hTd
  set b := a j - D.ρ j.1 * D.a j.1 * M.place h j / T with hb
  have e : ∀ w : Vec m, a j - D.best n (M.place h) w j = -((Pi.single j (D.lead j.1 n / T) : Vec m) ⬝ᵥ w - b) := fun w => by
    rw [single_dotProduct, Law.best, hb, ← hTd]; field_simp; ring
  have e2 : (Pi.single j (D.lead j.1 n / T) : Vec m) ⬝ᵥ M.C h *ᵥ Pi.single j (D.lead j.1 n / T) = (D.lead j.1 n / T) ^ 2 * M.C h j j := by
    rw [single_dotProduct, mulVec_single]; simp; ring
  have h1 := M.square hY h (Pi.single j (D.lead j.1 n / T)) b
  have mm : Measurable fun w : Vec m => M.bel h w * ENNReal.ofReal (((Pi.single j (D.lead j.1 n / T) : Vec m) ⬝ᵥ w - b) ^ 2) := (M.bel_meas h).mul (((meas_dot measurable_const measurable_id).sub_const b).pow_const 2).ennreal_ofReal
  calc _ = ∫⁻ w, ENNReal.ofReal (D.toil j.1 n) * (M.bel h w * ENNReal.ofReal (((Pi.single j (D.lead j.1 n / T) : Vec m) ⬝ᵥ w - b) ^ 2)) := lintegral_congr fun w => by
        rw [e, neg_sq, ENNReal.ofReal_mul ht]; ring
    _ = _ := by
        rw [lintegral_const_mul _ mm, h1, ← ENNReal.ofReal_mul ht, e2, e, neg_sq]
        congr 1
        rw [mul_add]; congr 1
        unfold Law.toil Law.cares; rw [← hTd]; field_simp

/-- What lies outside the bounds, by the truth. -/
noncomputable def far (D : Law m) (R : Fin m → ℝ) (n : ℕ) (w : Vec m) : ℝ≥0∞ := ∑ j : Fin m × Bool, ENNReal.ofReal (2 * D.cares j.1 n) * ENNReal.ofReal ((w j - clip (R j.1) (w j)) ^ 2)

lemma clip_meas (r : ℝ) : Measurable (clip r) := measurable_const.max (measurable_const.min measurable_id)
lemma out_meas (r : ℝ) (j : Fin m × Bool) : Measurable fun w : Vec m => ENNReal.ofReal ((w j - clip r (w j)) ^ 2) :=
  (((measurable_pi_apply j).sub ((clip_meas r).comp (measurable_pi_apply j))).pow_const 2).ennreal_ofReal
lemma far_meas (n) : Measurable (far D R n) := Finset.measurable_sum _ fun j _ => (out_meas _ j).const_mul _

/-- A mean out of bounds is no farther out than the truth is thought to be. -/
lemma mean_out (hY : 0 < Y) (hR : ∀ i, 0 ≤ R i) (h) (j : Fin m × Bool) : ENNReal.ofReal ((M.mean h j - clip (R j.1) (M.mean h j)) ^ 2) ≤ ∫⁻ w, M.bel h w * ENNReal.ofReal ((w j - clip (R j.1) (w j)) ^ 2) := by
  have hC := form_nonneg (M.pos h) (Pi.single j 1)
  have h1 := M.square hY h (Pi.single j 1) (clip (R j.1) (M.mean h j))
  have h2 := M.square hY h (Pi.single j 1) (M.mean h j)
  simp only [single_dotProduct, one_mul] at h1 h2 hC
  rw [sub_self, zero_pow two_ne_zero, zero_add] at h2
  have h3 : ∫⁻ w, M.bel h w * ENNReal.ofReal ((w j - clip (R j.1) (M.mean h j)) ^ 2) ≤ (∫⁻ w, M.bel h w * ENNReal.ofReal ((w j - clip (R j.1) (w j)) ^ 2)) + ∫⁻ w, M.bel h w * ENNReal.ofReal ((w j - M.mean h j) ^ 2) := by
    have m1 : Measurable fun w : Vec m => M.bel h w * ENNReal.ofReal ((w j - clip (R j.1) (w j)) ^ 2) := (M.bel_meas h).mul (out_meas _ j)
    rw [← lintegral_add_left m1]
    refine lintegral_mono fun w => ?_
    rw [← mul_add, ← ENNReal.ofReal_add (sq_nonneg _) (sq_nonneg _)]
    exact mul_le_mul_right (ENNReal.ofReal_le_ofReal (clip_square (hR _) _ _)) _
  rw [h1, h2, ENNReal.ofReal_add (sq_nonneg _) hC] at h3
  exact (ENNReal.add_le_add_iff_right ENNReal.ofReal_ne_top).1 h3

/-! ### What the agent loses -/

/-- Room for the best act by any mean that is held within `R`, the stray and the kick. -/
def Room (D : Law m) (s δ R L : Fin m → ℝ) : Prop := ∀ i, ((0 ≤ δ i ∧ 0 ≤ s i) ∧ 0 ≤ R i) ∧ D.k i / D.t i * R i + √(s i) + δ i ≤ L i / D.k i

/-- The place is in bounds, and no place in bounds can tell more than the chance in the pay blurs. -/
def Fit (M : Memory m W H Y) (L : Fin m → ℝ) (h : H) : Prop := (∀ j, |M.place h j| ≤ L j.1) ∧ ∀ z : Vec m, (∀ j, |z j| ≤ L j.1) → z ⬝ᵥ M.C h *ᵥ z ≤ Y ^ 2

variable {L : Fin m → ℝ}

lemma aim_in (hR : Room D s δ R L) (n) {h} (hx : ∀ j, |M.place h j| ≤ L j.1) (j : Fin m × Bool) : |aim M D R n h j| ≤ L j.1 - √(s j.1) - δ j.1 := by
  have ht := D.t_pos j.1; have hk := D.k_ge j.1; have hT := D.den_pos j.1 n; have h0 := (D.stay_ok j.1 n).1; have hρ := D.hρ j.1
  have hL : 0 ≤ L j.1 := (abs_nonneg _).trans (hx j)
  have hr := (hR j.1).1.2
  have hl : |D.lead j.1 n| ≤ D.k j.1 := by
    rcases le_total 0 (D.a j.1) with h | h
    · have := D.lead_up j.1 h n; exact abs_le.2 ⟨by linarith, this.2⟩
    · have := D.lead_down j.1 h n; have h1 : 0 ≤ 1 / D.k j.1 := by positivity
      exact abs_le.2 ⟨by linarith, by linarith⟩
  rw [aim, Law.best, abs_div, abs_of_pos hT, div_le_iff₀ hT]
  have h1 : |D.lead j.1 n * clip (R j.1) (M.mean h j) + D.ρ j.1 * D.a j.1 * M.place h j| ≤ D.k j.1 * R j.1 + D.ρ j.1 * |D.a j.1| * L j.1 := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg hρ]
    exact add_le_add (mul_le_mul hl (clip_in hr _) (abs_nonneg _) (by linarith)) (mul_le_mul_of_nonneg_left (hx j) (by positivity))
  have h2 : D.ρ j.1 * |D.a j.1| = (1 - 1 / D.k j.1) * D.t j.1 := by rw [← D.carry, div_mul_cancel₀ _ ht.ne']
  have h3 := (hR j.1).2
  have h4 := mul_le_mul_of_nonneg_right h3 ht.le
  have e : (D.k j.1 / D.t j.1 * R j.1 + √(s j.1) + δ j.1) * D.t j.1 = D.k j.1 * R j.1 + (√(s j.1) + δ j.1) * D.t j.1 := by field_simp; ring
  rw [e] at h4; rw [h2] at h1
  have h5 : 0 ≤ L j.1 - √(s j.1) - δ j.1 := by
    have : L j.1 / D.k j.1 ≤ L j.1 := div_le_self hL hk
    have : 0 ≤ D.k j.1 / D.t j.1 * R j.1 := by positivity
    linarith
  have h6 : D.t j.1 ≤ D.q j.1 + D.stay j.1 n + D.ρ j.1 := by unfold Law.t; linarith
  have h7 := mul_le_mul_of_nonneg_left h6 h5
  have e2 : (1 - 1 / D.k j.1) * D.t j.1 * L j.1 = L j.1 * D.t j.1 - L j.1 / D.k j.1 * D.t j.1 := by ring
  rw [e2] at h1; linarith

lemma lands_in (hR : Room D s δ R L) (n) {h} (hx : ∀ j, |M.place h j| ≤ L j.1) {e : Vec m} (he : ∀ j, |e j| ≤ √(s j.1)) (ε j) : |lands δ (aim M D R n h + e) ε j| ≤ L j.1 := by
  have h1 := aim_in M hR n hx j
  have h2 := he j; have h3 := (hR j.1).1.1.1
  have h4 : |δ j.1 * sgn (ε j)| = δ j.1 := by rw [abs_mul, abs_of_nonneg h3]; cases ε j <;> simp [sgn]
  rw [lands, Pi.add_apply]
  exact (abs_add_le _ _).trans (by rw [h4]; linarith [abs_add_le (aim M D R n h j) (e j)])

lemma stray_in (e : Fin m × Bool → SignType) (j) : |stray s e j| ≤ √(s j.1) := by
  rw [stray, abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
  refine mul_le_of_le_one_right (Real.sqrt_nonneg _) ?_
  cases e j <;> simp

/-- **The best stray is no worse than keeping to any plan.** -/
lemma improve (hY : 0 < Y) (hR : Room D s δ R L) (N n) {h} (hf : Fit M L h) {e : Fin m × Bool → SignType} (he : ∀ e', ask M D s δ R N n h e ≤ ask M D s δ R N n h e') (J : Fin m × Bool → Fin (N + 1)) :
    ask M D s δ R N n h e + ∑ j, D.cares j.1 n * M.C h j j ≤ plan D s δ Y (n + 1) (fun j => J j) 0 (M.C h) := by
  set b : Vec m := fun j => if 0 < (J j : ℕ) then s j.1 else 0 with hb
  have hb0 : ∀ j, 0 ≤ b j := fun j => by simp only [hb]; split_ifs; exacts [(hR j.1).1.1.2, le_rfl]
  have hbs : ∀ j, b j ≤ s j.1 := fun j => by simp only [hb]; split_ifs; exacts [le_rfl, (hR j.1).1.1.2]
  let J' : Fin m × Bool → Fin (N + 1) := fun j => ⟨(J j : ℕ) - 1, by have := (J j).2; omega⟩
  let pickη : (Fin m × Bool → Bool) → Fin m × Bool → SignType := fun η j => if 0 < (J j : ℕ) then (if η j then 1 else -1) else 0
  have e1 : ∀ η, stray s (pickη η) = aside b η := fun η => by
    funext j
    simp only [stray, aside, pickη, hb]
    split_ifs with h1 h2 <;> simp [sgn, *]
  have h1 : ∀ η, ask M D s δ R N n h e ≤ 2 * ∑ j, D.toil j.1 n * b j + toss fun ε => plan D s δ Y n (fun j => J' j) 0 (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + aside b η) ε) (M.C h)) := fun η => by
    refine (he (pickη η)).trans ?_
    rw [ask, e1]
    simp only [aside_sq hb0]
    exact add_le_add_right (toss_le fun ε => Finset.inf'_le _ (mem_univ J')) _
  have h2 := toss_le h1
  rw [toss_const, toss_add, toss_const] at h2
  have h3 := plan_told (D := D) (s := s) (δ := δ) hY (fun i => (hR i).1.1.2) (M.pos h) (p := aim M D R n h) hb0 (fun η ε => hf.2 _ (lands_in M hR n hf.1 (fun j => by
    have := aside_sq hb0 η j
    exact (Real.sqrt_le_sqrt (this.le.trans (hbs j))).trans' (by rw [Real.sqrt_sq_eq_abs])) ε)) n (fun j => J' j) (E := 0) (fun _ => le_rfl)
  have h4 := h2.trans (add_le_add_right h3 _)
  rw [plan, look_zero (M.pos h), sum_add_distrib]
  have e2 : 2 * ∑ j, D.toil j.1 n * b j = ∑ j, 2 * D.toil j.1 n * b j := by rw [mul_sum]; exact sum_congr rfl fun j _ => by ring
  rw [e2] at h4
  simp only [hb, J'] at h4 ⊢
  linarith

lemma plan_nonneg (hs : ∀ i, 0 ≤ s i) {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ} (hC : C.PosDef) : ∀ n J {E : Vec m}, (∀ j, 0 ≤ E j) → 0 ≤ plan D s δ Y n J E C
  | 0, _, _, _ => le_rfl
  | n + 1, J, E, hE => by
    have hi : ∀ j : Fin m × Bool, (0:ℝ) ≤ if 0 < J j then s j.1 else 0 := fun j => by have := hs j.1; split_ifs <;> simp [*]
    refine add_nonneg (sum_nonneg fun j _ => add_nonneg (mul_nonneg (mul_nonneg zero_le_two (D.toil_nonneg _ _)) (hi j)) (mul_nonneg (D.cares_nonneg _ _) ?_)) (plan_nonneg hs hC n _ fun j => ?_)
    · exact diag_nn (look_pos hC hE) j
    · have := hE j; have := hi j; positivity

lemma yet_nonneg (hs : ∀ i, 0 ≤ s i) {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ} (hC : C.PosDef) (N n) : 0 ≤ yet D s δ Y N n C :=
  Finset.le_inf' _ _ fun _ _ => plan_nonneg hs hC n _ fun _ => le_rfl

/-- What the bounds on the mean cost in all. -/
noncomputable def beyond (D : Law m) (R : Fin m → ℝ) : ℕ → Vec m → ℝ≥0∞
  | 0, _ => 0
  | n + 1, w => far D R n w + beyond D R n w

lemma beyond_meas : ∀ n, Measurable (beyond D R n)
  | 0 => measurable_const
  | n + 1 => (far_meas n).add (beyond_meas n)

/-- All circles. -/
noncomputable def lack (M : Memory m W H Y) (D : Law m) (n : ℕ) (w : Vec m) (h : H) (a : Vec m) : ℝ≥0∞ := ∑ i, lacks M D i n w h a

lemma lack_flat (n w h a) : lack M D n w h a = ∑ j : Fin m × Bool, ENNReal.ofReal (D.toil j.1 n * (a j - D.best n (M.place h) w j) ^ 2) := by
  simp only [lack, lacks]; rw [← Fintype.sum_prod_type (f := fun j : Fin m × Bool => ENNReal.ofReal (D.toil j.1 n * (a j - D.best n (M.place h) w j) ^ 2))]

lemma lacks_plain (i) : Memory.Plain (lacks M D i) := fun n => by
  refine Finset.measurable_sum _ fun c _ => ((Measurable.const_mul (Measurable.pow_const ?_ 2) _)).ennreal_ofReal
  exact ((measurable_pi_apply (i, c)).comp measurable_snd).sub ((measurable_pi_apply (i, c)).comp (best_meas n (M.mplace.comp measurable_fst.snd) measurable_fst.fst))
lemma lack_plain : Memory.Plain (lack M D) := fun n => Finset.measurable_sum _ fun i _ => lacks_plain M i n

/-- What one act lacks by the belief that chose it. -/
lemma act_lacks (hY : 0 < Y) (hR : ∀ i, 0 ≤ R i) (n h) (e : Vec m) : ∫⁻ w, M.bel h w * lack M D n w h (aim M D R n h + e) ≤ ENNReal.ofReal (2 * ∑ j, D.toil j.1 n * e j ^ 2 + ∑ j, D.cares j.1 n * M.C h j j) + ∫⁻ w, M.bel h w * far D R n w := by
  have hc : ∀ j : Fin m × Bool, 0 ≤ M.C h j j := fun j => diag_nn (M.pos h) j
  have h1 : ∫⁻ w, M.bel h w * lack M D n w h (aim M D R n h + e) = ∑ j : Fin m × Bool, ENNReal.ofReal (D.toil j.1 n * ((aim M D R n h + e) j - D.best n (M.place h) (M.mean h) j) ^ 2 + D.cares j.1 n * M.C h j j) := by
    simp only [lack_flat, mul_sum]
    have mm : ∀ j : Fin m × Bool, Measurable fun w : Vec m => M.bel h w * ENNReal.ofReal (D.toil j.1 n * ((aim M D R n h + e) j - D.best n (M.place h) w j) ^ 2) := fun j =>
      (M.bel_meas h).mul ((((((measurable_pi_apply j).comp (best_meas n measurable_const measurable_id)).const_sub _).pow_const 2).const_mul _).ennreal_ofReal)
    rw [lintegral_finsetSum _ fun j _ => mm j]
    exact sum_congr rfl fun j _ => one_lacks M hY n h _ j
  have h2 : ∫⁻ w, M.bel h w * far D R n w = ∑ j : Fin m × Bool, ENNReal.ofReal (2 * D.cares j.1 n) * ∫⁻ w, M.bel h w * ENNReal.ofReal ((w j - clip (R j.1) (w j)) ^ 2) := by
    simp only [far, mul_sum]
    have mm : ∀ j : Fin m × Bool, Measurable fun w : Vec m => M.bel h w * (ENNReal.ofReal (2 * D.cares j.1 n) * ENNReal.ofReal ((w j - clip (R j.1) (w j)) ^ 2)) := fun j => (M.bel_meas h).mul ((out_meas _ j).const_mul _)
    rw [lintegral_finsetSum _ fun j _ => mm j]
    refine sum_congr rfl fun j _ => ?_
    have mm : Measurable fun w : Vec m => M.bel h w * ENNReal.ofReal ((w j - clip (R j.1) (w j)) ^ 2) := (M.bel_meas h).mul (out_meas _ j)
    rw [← lintegral_const_mul _ mm]; exact lintegral_congr fun w => by ring
  have h3 : 2 * ∑ j, D.toil j.1 n * e j ^ 2 + ∑ j, D.cares j.1 n * M.C h j j = ∑ j, (2 * (D.toil j.1 n * e j ^ 2) + D.cares j.1 n * M.C h j j) := by rw [mul_sum, sum_add_distrib]
  have h0 : ∀ j : Fin m × Bool, 0 ≤ 2 * (D.toil j.1 n * e j ^ 2) + D.cares j.1 n * M.C h j j := fun j => by have := hc j; have := D.toil_nonneg j.1 n; have := D.cares_nonneg j.1 n; positivity
  rw [h1, h2, h3, ENNReal.ofReal_sum_of_nonneg fun j _ => h0 j, ← sum_add_distrib]
  refine sum_le_sum fun j _ => ?_
  have h4 := mean_out M hY hR h j
  refine le_trans ?_ (add_le_add_right (mul_le_mul_right h4 _) _)
  have h5 := D.cares_nonneg j.1 n
  rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (h0 j) (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have hT := D.den_pos j.1 n
  have ht := D.toil_nonneg j.1 n
  have e1 : (aim M D R n h + e) j - D.best n (M.place h) (M.mean h) j = e j - D.lead j.1 n / (D.q j.1 + D.stay j.1 n + D.ρ j.1) * (M.mean h j - clip (R j.1) (M.mean h j)) := by
    simp only [aim, Pi.add_apply, Law.best]; field_simp; ring
  have e2 : D.toil j.1 n * (D.lead j.1 n / (D.q j.1 + D.stay j.1 n + D.ρ j.1)) ^ 2 = D.cares j.1 n := by unfold Law.toil Law.cares; field_simp
  rw [e1, ← e2]
  have h6 := mul_nonneg ht (sq_nonneg (e j + D.lead j.1 n / (D.q j.1 + D.stay j.1 n + D.ρ j.1) * (M.mean h j - clip (R j.1) (M.mean h j))))
  nlinarith

/-- **What the agent loses is no more than the best plan foresees**, from any record that fits, in the mean by what is believed there, and what lies out of its bounds. -/
theorem full_loses (hY : 0 < Y) (hR : Room D s δ R L) (N) : ∀ n h, Fit M L h → ∫⁻ w, M.bel h w * M.toll δ (lack M D) (full M D s δ R N) n w h ≤ ENNReal.ofReal (yet D s δ Y N n (M.C h)) + ∫⁻ w, M.bel h w * beyond D R n w
  | 0, h, _ => by simp [Memory.toll]
  | n + 1, h, hf => by
    have hY2 : 0 < Y ^ 2 := by positivity
    have hσ : ∀ n l, Measurable fun h => full M D s δ R N n h l := fun n l => (full_ok M N n).1 l
    have hs := fun i => (hR i).1.1.2
    set e := least (ask M D s δ R N n) h with he
    have h3 : ∀ l, full M D s δ R N n h l = aim M D R n h + stray s e := fun _ => rfl
    have my : Measurable fun h' => ENNReal.ofReal (yet D s δ Y N n (M.C h')) := ((yet_meas N n).comp M.mC).ennreal_ofReal
    have mf : Measurable fun p : Vec m × H => ENNReal.ofReal (yet D s δ Y N n (M.C p.2)) + beyond D R n p.1 := (my.comp measurable_snd).add ((beyond_meas n).comp measurable_fst)
    have hz : ∀ ε, 0 ≤ yet D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + stray s e) ε) (M.C h)) := fun ε => yet_nonneg hs (Belief.stepP_posDef hY2 (M.pos h)) _ _
    have hin := lands_in M hR n hf.1 (stray_in (s := s) e)
    have h5 : ∀ l, ∫⁻ w, M.bel h w * M.go δ (M.toll δ (lack M D) (full M D s δ R N) n) w h l (aim M D R n h + stray s e) ≤ ENNReal.ofReal (toss fun ε => yet D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + stray s e) ε) (M.C h))) + ∫⁻ w, M.bel h w * beyond D R n w := fun l => by
      refine (M.onward hY (M.toll_meas (lack_plain M) hσ n) (g := fun w h' => ENNReal.ofReal (yet D s δ Y N n (M.C h')) + beyond D R n w) mf h l _ fun ε y => ?_).trans_eq ?_
      · have hf' : Fit M L (M.nx h l (lands δ (aim M D R n h + stray s e) ε) y) := ⟨fun j => by rw [M.place_nx]; exact hin ε j, fun z hz => by rw [M.C_nx]; exact (step_form_le hY2 (M.pos h) z).trans (hf.2 z hz)⟩
        refine (full_loses hY hR N n _ hf').trans_eq ?_
        simp only [mul_add]
        rw [lintegral_add_left ((M.bel_meas _).mul_const _), lintegral_mul_const _ (M.bel_meas _), M.bel_one, one_mul]
      · have h6 : ∀ w, M.go δ (fun w h' => ENNReal.ofReal (yet D s δ Y N n (M.C h')) + beyond D R n w) w h l (aim M D R n h + stray s e) = ENNReal.ofReal (toss fun ε => yet D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + stray s e) ε) (M.C h))) + beyond D R n w := fun w => by
          rw [M.go_still hY w h l _ (F := fun ε => ENNReal.ofReal (yet D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + stray s e) ε) (M.C h))) + beyond D R n w) fun ε y => by rw [M.C_nx], mid_add, mid_const, mid_toss hz]
        simp only [h6, mul_add]
        rw [lintegral_add_left ((M.bel_meas _).mul_const _), lintegral_mul_const _ (M.bel_meas _), M.bel_one, one_mul]
    rw [M.toll_mean (lack_plain M) hσ]
    simp only [h3]
    refine (mid_mono fun l => add_le_add (act_lacks M hY (fun i => (hR i).1.2) n h (stray s e)) (h5 l)).trans ?_
    rw [mid_const]
    have h7 : ∫⁻ w, M.bel h w * beyond D R (n + 1) w = (∫⁻ w, M.bel h w * far D R n w) + ∫⁻ w, M.bel h w * beyond D R n w := by
      simp only [beyond, mul_add]; exact lintegral_add_left ((M.bel_meas h).mul (far_meas n)) _
    have hc : ∀ j : Fin m × Bool, 0 ≤ M.C h j j := fun j => diag_nn (M.pos h) j
    have h8 : 0 ≤ 2 * ∑ j, D.toil j.1 n * stray s e j ^ 2 + ∑ j, D.cares j.1 n * M.C h j j := add_nonneg (mul_nonneg zero_le_two (sum_nonneg fun j _ => mul_nonneg (D.toil_nonneg _ _) (sq_nonneg _))) (sum_nonneg fun j _ => mul_nonneg (D.cares_nonneg _ _) (hc j))
    have h9 : 2 * ∑ j, D.toil j.1 n * stray s e j ^ 2 + ∑ j, D.cares j.1 n * M.C h j j + (toss fun ε => yet D s δ Y N n (Belief.stepP (Y ^ 2) (lands δ (aim M D R n h + stray s e) ε) (M.C h))) ≤ yet D s δ Y N (n + 1) (M.C h) :=
      Finset.le_inf' _ _ fun J _ => by have := improve M hY hR N n hf ((full_ok M N n).2 h) J; rw [ask] at this; linarith
    rw [h7, add_add_add_comm, ← ENNReal.ofReal_add h8 (toss_nonneg hz)]
    exact add_le_add_left (ENNReal.ofReal_le_ofReal h9) _

end Agent

/-! ### Tolls add up -/

namespace Memory
variable (M : Memory m W H Y) {δ : Fin m → ℝ} {c d : ℕ → Vec m → H → Vec m → ℝ≥0∞} {σ : ℕ → H → W → Vec m}

lemma go_two (f g : Vec m → H → ℝ≥0∞) (hf : Measurable fun p : Vec m × H => f p.1 p.2) (w h l a) : M.go δ (fun w h => f w h + g w h) w h l a = M.go δ f w h l a + M.go δ g w h l a := M.go_add hf w h l a

lemma toll_add (hc : Plain c) (hσ : ∀ n l, Measurable fun h => σ n h l) (n) : ∀ w h, M.toll δ (fun n w h a => c n w h a + d n w h a) σ n w h = M.toll δ c σ n w h + M.toll δ d σ n w h := by
  induction n with
  | zero => exact fun _ _ => (add_zero _).symm
  | succ n ih =>
    intro w h
    have e : M.toll δ (fun n w h a => c n w h a + d n w h a) σ n = fun w h => M.toll δ c σ n w h + M.toll δ d σ n w h := by funext w h; exact ih w h
    simp only [toll]
    rw [e, ← mid_add]
    congr 1; funext l
    rw [M.go_two _ _ (M.toll_meas hc hσ n)]; ring

lemma toll_sum {ι : Type*} (S : Finset ι) {c : ι → ℕ → Vec m → H → Vec m → ℝ≥0∞} (hc : ∀ i, Plain (c i)) (hσ : ∀ n l, Measurable fun h => σ n h l) (n w h) : M.toll δ (fun n w h a => ∑ i ∈ S, c i n w h a) σ n w h = ∑ i ∈ S, M.toll δ (c i) σ n w h := by
  classical
  induction S using Finset.induction_on with
  | empty =>
    simp only [sum_empty]
    induction n generalizing w h with
    | zero => rfl
    | succ n ih =>
      have e : M.toll δ (fun _ _ _ _ => (0 : ℝ≥0∞)) σ n = fun _ _ => 0 := by funext w h; exact ih w h
      simp [toll, e, go, mid]
  | insert i S hi ih =>
    simp only [sum_insert hi]
    rw [M.toll_add (hc i) hσ, ih]

/-- What is owed at each act whatever is done, is owed in all. -/
lemma toll_least (hY : 0 < Y) {q : ℕ → ℝ≥0∞} (h : ∀ n w h a, q n ≤ c n w h a) (n) : ∀ w h, ∑ i ∈ range n, q i ≤ M.toll δ c σ n w h := by
  induction n with
  | zero => exact fun _ _ => by simp
  | succ n ih =>
    intro w h'
    rw [sum_range_succ, add_comm, toll, ← mid_const (O := W) (q n + ∑ i ∈ range n, q i)]
    refine mid_mono fun l => add_le_add (h n w h' _) ?_
    refine le_trans ?_ (M.go_mono (f := fun _ _ => ∑ i ∈ range n, q i) fun ε y => ih w _)
    rw [M.go_still hY w h' l _ (F := fun _ => ∑ i ∈ range n, q i) fun _ _ => rfl, mid_const]

end Memory

/-! ### The floor -/

section Floor
variable (M : Memory m W H Y) {D : Law m} {δ : Fin m → ℝ} {σ : ℕ → H → W → Vec m}

/-- The unit across `w` in circle `i`: whoever lives well in `w` doesn't go along it. -/
noncomputable def turn (i : Fin m) (w : Vec m) : Vec m := fun j =>
  if j.1 = i then
    if w (i, true) ^ 2 + w (i, false) ^ 2 = 0 then (if j.2 then 1 else 0)
    else (if j.2 then -w (i, false) else w (i, true)) / √(w (i, true) ^ 2 + w (i, false) ^ 2)
  else 0

lemma turn_ok (i : Fin m) (w : Vec m) : turn i w (i, true) ^ 2 + turn i w (i, false) ^ 2 = 1 ∧ turn i w (i, true) * w (i, true) + turn i w (i, false) * w (i, false) = 0 ∧ ∀ j : Fin m × Bool, j.1 ≠ i → turn i w j = 0 := by
  refine ⟨?_, ?_, fun j hj => by simp [turn, hj]⟩
  · by_cases h : w (i, true) ^ 2 + w (i, false) ^ 2 = 0
    · simp [turn, h]
    · have h2 : √(w (i, true) ^ 2 + w (i, false) ^ 2) ^ 2 = w (i, true) ^ 2 + w (i, false) ^ 2 := Real.sq_sqrt (by positivity)
      simp only [turn, h, ite_true, ite_false, div_pow, h2, Bool.false_eq_true]
      field_simp; ring
  · by_cases h : w (i, true) ^ 2 + w (i, false) ^ 2 = 0
    · have h1 : w (i, true) = 0 := by nlinarith [sq_nonneg (w (i, true)), sq_nonneg (w (i, false))]
      simp [turn, h1]
    · simp only [turn, h, ite_true, ite_false, Bool.false_eq_true]; ring

lemma turn_meas (i : Fin m) : Measurable (turn i) := by
  refine Measurable.of_eval fun j => ?_
  have m1 : ∀ c, Measurable fun w : Vec m => w (i, c) := fun c => measurable_pi_apply _
  have m2 : Measurable fun w : Vec m => w (i, true) ^ 2 + w (i, false) ^ 2 := ((m1 true).pow_const 2).add ((m1 false).pow_const 2)
  unfold turn
  obtain ⟨l, c⟩ := j
  by_cases hj : l = i
  · cases c
    · simp only [hj, ite_true, Bool.false_eq_true, ite_false]
      exact Measurable.ite (m2 (measurableSet_singleton 0)) measurable_const ((m1 true).div m2.sqrt)
    · simp only [hj, ite_true]
      exact Measurable.ite (m2 (measurableSet_singleton 0)) measurable_const ((m1 false).neg.div m2.sqrt)
  · simp only [hj, ite_false]; exact measurable_const

lemma turn_dot (i : Fin m) (w x : Vec m) : x ⬝ᵥ turn i w = x (i, true) * turn i w (i, true) + x (i, false) * turn i w (i, false) := by
  rw [dotProduct, Fintype.sum_prod_type, sum_eq_single i]
  · simp
  · intro l _ hl; simp [(turn_ok i w).2.2 (l, true) hl, (turn_ok i w).2.2 (l, false) hl]
  · simp

/-- What the record knows across `w`, and what the place yet will show of it. -/
noncomputable def tale (D : Law m) (i : Fin m) (w : Vec m) (h : H) : ℝ := turn i w ⬝ᵥ (M.C h)⁻¹ *ᵥ turn i w + (D.k i - 1) * (M.place h ⬝ᵥ turn i w) ^ 2 / Y ^ 2

lemma tale_nonneg (i w h) : 0 ≤ tale M D i w h := by
  have := form_nonneg (M.pos h).inv (turn i w); have := D.k_ge i
  have h1 : 0 ≤ D.k i - 1 := by linarith
  unfold tale; positivity

lemma tale_meas (i) : Measurable fun p : Vec m × H => tale M D i p.1 p.2 := by
  have h1 : Measurable fun p : Vec m × H => turn i p.1 := (turn_meas i).comp measurable_fst
  exact (meas_dot h1 (meas_mulVec ((meas_inv M.mC).comp measurable_snd) h1)).add ((((meas_dot (M.mplace.comp measurable_snd) h1).pow_const 2).const_mul _).div_const _)

/-- **One act tells across `w` what the kick shows, and what is paid for in `w`**: the best act there lies along `w`, but for what is left of the old place. -/
lemma tale_step (hY : 0 < Y) (i : Fin m) (n w h) (a : Vec m) : toss (fun ε => turn i w ⬝ᵥ (Belief.stepP (Y ^ 2) (lands δ a ε) (M.C h))⁻¹ *ᵥ turn i w + (D.k i - 1) * (lands δ a ε ⬝ᵥ turn i w) ^ 2 / Y ^ 2) ≤
    tale M D i w h + D.k i * δ i ^ 2 / Y ^ 2 + 2 * D.k i ^ 2 / (D.t i * Y ^ 2) * ∑ c : Bool, D.toil i n * (a (i, c) - D.best n (M.place h) w (i, c)) ^ 2 := by
  have hY2 : 0 < Y ^ 2 := by positivity
  have hk := D.k_ge i; have ht := D.t_pos i; have hT := D.den_pos i n
  obtain ⟨u1, u2, u3⟩ := turn_ok i w
  set u := turn i w with hu
  have e1 : ∀ ε, u ⬝ᵥ (Belief.stepP (Y ^ 2) (lands δ a ε) (M.C h))⁻¹ *ᵥ u + (D.k i - 1) * (lands δ a ε ⬝ᵥ u) ^ 2 / Y ^ 2 = u ⬝ᵥ (M.C h)⁻¹ *ᵥ u + D.k i / Y ^ 2 * (a ⬝ᵥ u + ∑ j, (δ j.1 * u j) * sgn (ε j)) ^ 2 := fun ε => by
    have e2 : a ⬝ᵥ u + ∑ j, (δ j.1 * u j) * sgn (ε j) = lands δ a ε ⬝ᵥ u := by
      simp only [dotProduct, lands, ← sum_add_distrib]; exact sum_congr rfl fun j _ => by ring
    have e3 : u ⬝ᵥ (Belief.stepP (Y ^ 2) (lands δ a ε) (M.C h))⁻¹ *ᵥ u = u ⬝ᵥ (M.C h)⁻¹ *ᵥ u + (lands δ a ε ⬝ᵥ u) ^ 2 / Y ^ 2 := by
      rw [Belief.stepP_inv hY2 (M.pos h), add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, vecMulVec_mulVec, smul_eq_mul]
      congr 1
      simp only [dotProduct_smul, op_smul_eq_smul, smul_eq_mul]
      rw [dotProduct_comm u]; ring
    rw [e2, e3]; ring
  have e4 : ∑ j, (δ j.1 * u j) ^ 2 = δ i ^ 2 := by
    rw [Fintype.sum_prod_type, sum_eq_single i]
    · simp only [Fintype.sum_bool]; linear_combination δ i ^ 2 * u1
    · intro l _ hl; simp [u3 (l, true) hl, u3 (l, false) hl]
    · simp
  simp only [e1]
  rw [toss_add, toss_const, toss_mul, toss_sq, e4, tale, ← hu]
  set g := D.ρ i * D.a i / (D.q i + D.stay i n + D.ρ i) with hg
  set ξ : Bool → ℝ := fun c => a (i, c) - D.best n (M.place h) w (i, c) with hξ
  set z := M.place h ⬝ᵥ u with hz
  have e5 : a ⬝ᵥ u = (ξ true * u (i, true) + ξ false * u (i, false)) + g * z := by
    rw [hz, hu, turn_dot, turn_dot, ← hu]
    simp only [hξ, Law.best, hg]
    field_simp
    linear_combination (D.lead i n) * u2
  have g1 : D.k i ^ 2 * g ^ 2 ≤ (D.k i - 1) ^ 2 := by
    have h1 := mul_le_mul_of_nonneg_left (D.carried i n) (by linarith : 0 ≤ D.k i)
    rw [← hg, mul_sub, mul_one, mul_one_div_cancel (by linarith)] at h1
    have h2 := pow_le_pow_left₀ (by positivity) h1 2
    rwa [mul_pow, sq_abs] at h2
  have h4 : (ξ true * u (i, true) + ξ false * u (i, false)) ^ 2 ≤ ξ true ^ 2 + ξ false ^ 2 := by
    have : (ξ true ^ 2 + ξ false ^ 2) * (u (i, true) ^ 2 + u (i, false) ^ 2) = ξ true ^ 2 + ξ false ^ 2 := by rw [u1, mul_one]
    nlinarith [sq_nonneg (ξ true * u (i, false) - ξ false * u (i, true))]
  have h5 : D.k i * (a ⬝ᵥ u) ^ 2 ≤ D.k i ^ 2 * (ξ true ^ 2 + ξ false ^ 2) + (D.k i - 1) * z ^ 2 := by
    rw [e5]
    set A := ξ true * u (i, true) + ξ false * u (i, false)
    refine le_trans ?_ (add_le_add_left (mul_le_mul_of_nonneg_left h4 (sq_nonneg _)) _)
    rcases eq_or_lt_of_le hk with h7 | h7
    · rw [← h7] at g1 ⊢
      have : g = 0 := by nlinarith [sq_nonneg g]
      rw [this]; linarith
    · have hk1 : 0 < D.k i - 1 := by linarith
      have h8 : D.k i ^ 2 * A ^ 2 + D.k i ^ 2 * g ^ 2 / (D.k i - 1) * z ^ 2 - D.k i * (A + g * z) ^ 2 = D.k i / (D.k i - 1) * ((D.k i - 1) * A - g * z) ^ 2 := by field_simp; ring
      have h9 : 0 ≤ D.k i / (D.k i - 1) * ((D.k i - 1) * A - g * z) ^ 2 := by positivity
      have h10 : D.k i ^ 2 * g ^ 2 / (D.k i - 1) * z ^ 2 ≤ (D.k i - 1) * z ^ 2 := by
        refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
        rw [div_le_iff₀ hk1]; linarith
      linarith
  have h6 : ξ true ^ 2 + ξ false ^ 2 ≤ 2 / D.t i * ∑ c : Bool, D.toil i n * ξ c ^ 2 := by
    rw [Fintype.sum_bool, ← mul_add, ← mul_assoc]
    refine le_mul_of_one_le_left (by positivity) ?_
    rw [div_mul_eq_mul_div, le_div_iff₀ ht]; linarith [D.toil_ge i n]
  have h7 := mul_le_mul_of_nonneg_left h6 (sq_nonneg (D.k i))
  have h8 : D.k i / Y ^ 2 * ((a ⬝ᵥ u) ^ 2 + δ i ^ 2) ≤ 1 / Y ^ 2 * (D.k i ^ 2 * (2 / D.t i * ∑ c : Bool, D.toil i n * ξ c ^ 2) + (D.k i - 1) * z ^ 2 + D.k i * δ i ^ 2) := by
    rw [div_mul_eq_mul_div, one_div_mul_eq_div]
    exact div_le_div_of_nonneg_right (by linarith) hY2.le
  refine (add_le_add_right h8 _).trans_eq ?_
  simp only [hξ]; field_simp; ring

/-- What can't be known along `u` is what the record doesn't hold there (Cauchy). -/
lemma pair_owes (h i) (w : Vec m) {A : ℝ} (hA : 0 < A) : 2 / A ≤ (M.C h (i, true) (i, true) + M.C h (i, false) (i, false)) + 1 / A ^ 2 * tale M D i w h := by
  have hC := M.pos h
  obtain ⟨u1, u2, u3⟩ := turn_ok i w
  set u := turn i w with hu
  have uu : u ⬝ᵥ u = 1 := by rw [hu, turn_dot, ← hu]; linarith
  -- the other unit of the circle
  set u' : Vec m := Pi.single (i, true) (-u (i, false)) + Pi.single (i, false) (u (i, true)) with hu'
  have eu : u = Pi.single (i, true) (u (i, true)) + Pi.single (i, false) (u (i, false)) := by
    funext ⟨l, c⟩
    by_cases hl : l = i
    · subst hl; cases c <;> simp
    · rw [u3 _ hl]; simp [hl]
  have form : ∀ p q : ℝ, (Pi.single (i, true) p + Pi.single (i, false) q : Vec m) ⬝ᵥ M.C h *ᵥ (Pi.single (i, true) p + Pi.single (i, false) q) = p ^ 2 * M.C h (i, true) (i, true) + p * q * (M.C h (i, true) (i, false) + M.C h (i, false) (i, true)) + q ^ 2 * M.C h (i, false) (i, false) := fun p q => by
    rw [mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add]
    simp only [single_dotProduct, mulVec_single, Pi.smul_apply, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, Matrix.col_apply]; ring
  have h1 : u ⬝ᵥ M.C h *ᵥ u ≤ M.C h (i, true) (i, true) + M.C h (i, false) (i, false) := by
    have h2 := form_nonneg hC u'
    rw [hu', form] at h2
    have h3 := form (u (i, true)) (u (i, false))
    rw [← eu] at h3
    rw [h3]; linear_combination h2 + (M.C h (i, true) (i, true) + M.C h (i, false) (i, false)) * u1
  have h4 := form_nonneg hC (u - (1 / A) • (M.C h)⁻¹ *ᵥ u)
  rw [mulVec_sub, mulVec_smul, (undo hC u).2, sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_dotProduct, dotProduct_smul, symm_form hC u ((M.C h)⁻¹ *ᵥ u), (undo hC u).2, uu, dotProduct_comm ((M.C h)⁻¹ *ᵥ u)] at h4
  simp only [smul_eq_mul, mul_one] at h4
  have h5 : u ⬝ᵥ (M.C h)⁻¹ *ᵥ u ≤ tale M D i w h := by
    have := D.k_ge i; have h6 : 0 ≤ D.k i - 1 := by linarith
    rw [tale, ← hu]; exact le_add_of_nonneg_right (by positivity)
  have h7 := mul_le_mul_of_nonneg_left h5 (by positivity : 0 ≤ 1 / A ^ 2)
  have e : 1 / A * (1 / A * (u ⬝ᵥ (M.C h)⁻¹ *ᵥ u)) = 1 / A ^ 2 * (u ⬝ᵥ (M.C h)⁻¹ *ᵥ u) := by field_simp
  rw [e] at h4
  have e2 : 2 / A = 1 / A + 1 / A := by ring
  linarith

/-- The weights by which the acts are read, and what is behind them. `q`: weights by acts left. -/
noncomputable def past (q : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => past q n + ∑ i ∈ range n, q i

/-- **What the record tells of `w` over the whole life is no more than the start, the kicks, and what is paid for**, by any weights. -/
lemma tale_all (hY : 0 < Y) (hσ : ∀ n l, Measurable fun h => σ n h l) (i : Fin m) {q : ℕ → ℝ} (hq : ∀ n, 0 ≤ q n) (n) : ∀ w h,
    M.toll δ (fun n w h _ => ENNReal.ofReal (q n * tale M D i w h)) σ n w h ≤ ENNReal.ofReal (past q n * (D.k i * δ i ^ 2 / Y ^ 2)) +
      ENNReal.ofReal (∑ l ∈ range n, q l) * (ENNReal.ofReal (tale M D i w h) + ENNReal.ofReal (2 * D.k i ^ 2 / (D.t i * Y ^ 2)) * M.toll δ (lacks M D i) σ n w h) := by
  have hk := D.k_ge i; have ht := D.t_pos i
  have hS : ∀ n, 0 ≤ ∑ l ∈ range n, q l := fun n => sum_nonneg fun _ _ => hq _
  have hpast : ∀ n, 0 ≤ past q n := fun n => by induction n with
    | zero => exact le_rfl
    | succ n ih => exact add_nonneg ih (hS n)
  set κ := 2 * D.k i ^ 2 / (D.t i * Y ^ 2) with hκ
  have hκ0 : 0 ≤ κ := by positivity
  set β := D.k i * δ i ^ 2 / Y ^ 2 with hβ
  have hβ0 : 0 ≤ β := by positivity
  induction n with
  | zero => intro w h; simp [Memory.toll]
  | succ n ih =>
    intro w h
    have mt : Measurable fun p : Vec m × H => ENNReal.ofReal (tale M D i p.1 p.2) := (tale_meas M i).ennreal_ofReal
    have ml := M.toll_meas (δ := δ) (lacks_plain M (D := D) i) hσ n
    have h1 : ∀ l, M.go δ (M.toll δ (fun n w h _ => ENNReal.ofReal (q n * tale M D i w h)) σ n) w h l (σ n h l) ≤ ENNReal.ofReal (past q n * β) + ENNReal.ofReal (∑ l ∈ range n, q l) * (ENNReal.ofReal (tale M D i w h) + ENNReal.ofReal β + ENNReal.ofReal κ * (lacks M D i n w h (σ n h l) + M.go δ (M.toll δ (lacks M D i) σ n) w h l (σ n h l))) := fun l => by
      refine (M.go_mono (g := fun w h => ENNReal.ofReal (past q n * β) + ENNReal.ofReal (∑ l ∈ range n, q l) * (ENNReal.ofReal (tale M D i w h) + ENNReal.ofReal κ * M.toll δ (lacks M D i) σ n w h)) fun ε y => ih w _).trans ?_
      rw [M.go_add (f := fun _ _ => ENNReal.ofReal (past q n * β)) measurable_const, M.go_still hY w h l _ (f := fun _ _ => ENNReal.ofReal (past q n * β)) (F := fun _ => ENNReal.ofReal (past q n * β)) (fun _ _ => rfl), mid_const]
      refine add_le_add_right ?_ _
      rw [M.go_mul (f := fun w h => ENNReal.ofReal (tale M D i w h) + ENNReal.ofReal κ * M.toll δ (lacks M D i) σ n w h) (mt.add (ml.const_mul _)), M.go_add (f := fun w h => ENNReal.ofReal (tale M D i w h)) mt, M.go_mul (f := M.toll δ (lacks M D i) σ n) ml, mul_add (ENNReal.ofReal κ), ← add_assoc]
      refine mul_le_mul_right (add_le_add_left ?_ _) _
      rw [M.go_still hY w h l _ (f := fun w h => ENNReal.ofReal (tale M D i w h)) (F := fun ε => ENNReal.ofReal (turn i w ⬝ᵥ (Belief.stepP (Y ^ 2) (lands δ (σ n h l) ε) (M.C h))⁻¹ *ᵥ turn i w + (D.k i - 1) * (lands δ (σ n h l) ε ⬝ᵥ turn i w) ^ 2 / Y ^ 2)) fun ε y => by rw [tale, M.C_nx, M.place_nx]]
      rw [mid_toss fun ε => by
        have := form_nonneg (Belief.stepP_posDef (φ := lands δ (σ n h l) ε) (by positivity : 0 < Y ^ 2) (M.pos h)).inv (turn i w)
        have h1 : 0 ≤ D.k i - 1 := by linarith
        positivity]
      rw [lacks, ← ENNReal.ofReal_sum_of_nonneg fun c _ => mul_nonneg (D.toil_nonneg i n) (sq_nonneg _), ← ENNReal.ofReal_mul hκ0, ← ENNReal.ofReal_add (tale_nonneg M i w h) hβ0, ← ENNReal.ofReal_add (add_nonneg (tale_nonneg M i w h) hβ0) (mul_nonneg hκ0 (sum_nonneg fun c _ => mul_nonneg (D.toil_nonneg i n) (sq_nonneg _)))]
      exact ENNReal.ofReal_le_ofReal (tale_step M hY i n w h _)
    have h2 : M.toll δ (lacks M D i) σ (n + 1) w h = mid fun l => lacks M D i n w h (σ n h l) + M.go δ (M.toll δ (lacks M D i) σ n) w h l (σ n h l) := rfl
    rw [h2, ← mid_mul, ← mid_const (O := W) (ENNReal.ofReal (tale M D i w h)), ← mid_add, ← mid_mul, ← mid_const (O := W) (ENNReal.ofReal (past q (n + 1) * β)), ← mid_add]
    refine mid_mono fun l => (add_le_add_right (h1 l) _).trans ?_
    set X := lacks M D i n w h (σ n h l) + M.go δ (M.toll δ (lacks M D i) σ n) w h l (σ n h l)
    set S := ∑ l ∈ range n, q l with hSd
    have e1 : ENNReal.ofReal (past q (n + 1) * β) = ENNReal.ofReal (past q n * β) + ENNReal.ofReal S * ENNReal.ofReal β := by
      rw [← ENNReal.ofReal_mul (hS n), ← ENNReal.ofReal_add (mul_nonneg (hpast n) hβ0) (mul_nonneg (hS n) hβ0), past, add_mul]
    have e2 : ENNReal.ofReal (∑ l ∈ range (n + 1), q l) = ENNReal.ofReal S + ENNReal.ofReal (q n) := by rw [sum_range_succ, ENNReal.ofReal_add (hS n) (hq n)]
    have e3 : ENNReal.ofReal (q n * tale M D i w h) = ENNReal.ofReal (q n) * ENNReal.ofReal (tale M D i w h) := ENNReal.ofReal_mul (hq n)
    beta_reduce
    rw [e1, e2, e3]
    calc _ = ENNReal.ofReal (past q n * β) + ENNReal.ofReal S * ENNReal.ofReal β + ((ENNReal.ofReal S + ENNReal.ofReal (q n)) * ENNReal.ofReal (tale M D i w h) + ENNReal.ofReal S * (ENNReal.ofReal κ * X)) := by ring
      _ ≤ ENNReal.ofReal (past q n * β) + ENNReal.ofReal S * ENNReal.ofReal β + ((ENNReal.ofReal S + ENNReal.ofReal (q n)) * ENNReal.ofReal (tale M D i w h) + (ENNReal.ofReal S + ENNReal.ofReal (q n)) * (ENNReal.ofReal κ * X)) := by gcongr; exact le_self_add
      _ = _ := by ring

lemma past_sum (q : ℕ → ℝ) (n : ℕ) : past q n = ∑ i ∈ range n, q i * ((n - 1 - i : ℕ) : ℝ) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [past, ih, sum_range_succ, ← sum_add_distrib]
    simp only [Nat.add_sub_cancel, Nat.sub_self, Nat.cast_zero, mul_zero, add_zero]
    refine sum_congr rfl fun i hi => ?_
    have h1 := mem_range.1 hi
    rw [show n - i = (n - 1 - i) + 1 by omega]; push_cast; ring

lemma run_even (w : ℕ → ℝ) (r f : ℝ) (n : ℕ) : ∀ P, run w r (fun _ => f) n P = ∑ i ∈ range n, w i * (r / (P + ((n - 1 - i : ℕ) : ℝ) * f)) := by
  induction n with
  | zero => exact fun _ => rfl
  | succ n ih =>
    intro P
    rw [run, ih, sum_range_succ, add_comm]
    simp only [Nat.add_sub_cancel, Nat.sub_self, Nat.cast_zero, zero_mul, add_zero]
    refine congrArg (· + _) (sum_congr rfl fun i hi => ?_)
    have h1 := mem_range.1 hi
    rw [show n - i = (n - 1 - i) + 1 by omega]; push_cast; congr 2; ring

/-- **A floor for any agent, circle by circle**: what it loses there, in the mean by the belief it starts from, is no less than what is left to lose when all it paid for has told. It may see everything that is seen and draw lots; nothing else is asked of it. -/
theorem circle_floor (hY : 0 < Y) (hσ : ∀ n l, Measurable fun h => σ n h l) (i : Fin m) (N) (h) {P B : ℝ} (hP : 0 < P) (hT : ∀ w, Y ^ 2 * tale M D i w h ≤ P) (hB : 0 ≤ B)
    (hL : ∫⁻ w, M.bel h w * M.toll δ (lacks M D i) σ N w h ≤ ENNReal.ofReal B) : run (D.cares i) (Y ^ 2) (fun _ => D.k i * δ i ^ 2) N (P + 2 * D.k i ^ 2 / D.t i * B) ≤ B := by
  have hY2 : 0 < Y ^ 2 := by positivity
  have hk := D.k_ge i; have ht := D.t_pos i
  set P' := P + 2 * D.k i ^ 2 / D.t i * B with hP'
  have hP0 : 0 < P' := by positivity
  set A : ℕ → ℝ := fun n => (P' + ((N - 1 - n : ℕ) : ℝ) * (D.k i * δ i ^ 2)) / Y ^ 2 with hA
  have hA0 : ∀ n, 0 < A n := fun n => by simp only [hA]; positivity
  have hw := D.cares_nonneg i
  set q : ℕ → ℝ := fun n => D.cares i n / A n ^ 2 with hq
  have hq0 : ∀ n, 0 ≤ q n := fun n => div_nonneg (hw n) (sq_nonneg _)
  set β := D.k i * δ i ^ 2 / Y ^ 2 with hβ
  set κ := 2 * D.k i ^ 2 / (D.t i * Y ^ 2) with hκ
  have hβ0 : 0 ≤ β := by positivity
  have hκ0 : 0 ≤ κ := by positivity
  have hS : 0 ≤ ∑ l ∈ range N, q l := sum_nonneg fun _ _ => hq0 _
  have hp0 : 0 ≤ past q N := by rw [past_sum]; exact sum_nonneg fun l _ => mul_nonneg (hq0 l) (Nat.cast_nonneg _)
  let c1 : ℕ → Vec m → H → Vec m → ℝ≥0∞ := fun n _ h _ => ENNReal.ofReal (D.cares i n * (M.C h (i, true) (i, true) + M.C h (i, false) (i, false)))
  let c2 : ℕ → Vec m → H → Vec m → ℝ≥0∞ := fun n w h _ => ENNReal.ofReal (q n * tale M D i w h)
  have hc0 : ∀ h, 0 ≤ M.C h (i, true) (i, true) + M.C h (i, false) (i, false) := fun h => add_nonneg (diag_nn (M.pos h) _) (diag_nn (M.pos h) _)
  have p1 : Memory.Plain c1 := fun n => (((meas_entry (M.mC.comp measurable_fst.snd) _ _).add (meas_entry (M.mC.comp measurable_fst.snd) _ _)).const_mul _).ennreal_ofReal
  have p2 : Memory.Plain c2 := fun n => (((tale_meas M i).comp measurable_fst).const_mul _).ennreal_ofReal
  have h1 : ∀ w, ∑ n ∈ range N, ENNReal.ofReal (2 * D.cares i n / A n) ≤ M.toll δ c1 σ N w h + M.toll δ c2 σ N w h := fun w => by
    rw [← M.toll_add p1 hσ]
    refine M.toll_least hY (fun n w h a => ?_) N w h
    rw [← ENNReal.ofReal_add (mul_nonneg (hw n) (hc0 h)) (mul_nonneg (hq0 n) (tale_nonneg M i w h))]
    refine ENNReal.ofReal_le_ofReal ?_
    have h2 := mul_le_mul_of_nonneg_left (pair_owes M h i w (D := D) (hA0 n)) (hw n)
    calc _ = D.cares i n * (2 / A n) := by ring
      _ ≤ _ := h2
      _ = _ := by simp only [hq]; ring
  have h2 : ∫⁻ w, M.bel h w * M.toll δ c1 σ N w h ≤ ENNReal.ofReal B := by
    refine (M.no_more hY p1 (lacks_plain M i) hσ (fun n h a => ?_) N h).trans hL
    simp only [c1]
    rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
    have mm : ∀ c : Bool, Measurable fun w : Vec m => M.bel h w * ENNReal.ofReal (D.toil i n * (a (i, c) - D.best n (M.place h) w (i, c)) ^ 2) := fun c =>
      (M.bel_meas h).mul ((((((measurable_pi_apply (i, c)).comp (best_meas n measurable_const measurable_id)).const_sub _).pow_const 2).const_mul _).ennreal_ofReal)
    simp only [lacks, mul_sum]
    rw [lintegral_finsetSum _ fun c _ => mm c, Fintype.sum_bool, one_lacks M hY n h a (i, true), one_lacks M hY n h a (i, false), mul_add, ENNReal.ofReal_add (mul_nonneg (hw n) (diag_nn (M.pos h) _)) (mul_nonneg (hw n) (diag_nn (M.pos h) _))]
    exact add_le_add (ENNReal.ofReal_le_ofReal (le_add_of_nonneg_left (mul_nonneg (D.toil_nonneg _ _) (sq_nonneg _)))) (ENNReal.ofReal_le_ofReal (le_add_of_nonneg_left (mul_nonneg (D.toil_nonneg _ _) (sq_nonneg _))))
  have h3 : ∫⁻ w, M.bel h w * M.toll δ c2 σ N w h ≤ ENNReal.ofReal (past q N * β + (∑ l ∈ range N, q l) * (P / Y ^ 2 + κ * B)) := by
    have mt := (M.toll_meas (δ := δ) (lacks_plain M (D := D) i) hσ N).comp (measurable_id.prodMk measurable_const : Measurable fun w : Vec m => (w, h))
    have ml : Measurable fun w => M.bel h w * M.toll δ (lacks M D i) σ N w h := (M.bel_meas h).mul mt
    calc _ ≤ ∫⁻ w, (M.bel h w * (ENNReal.ofReal (past q N * β) + ENNReal.ofReal (∑ l ∈ range N, q l) * ENNReal.ofReal (P / Y ^ 2)) + ENNReal.ofReal (∑ l ∈ range N, q l) * ENNReal.ofReal κ * (M.bel h w * M.toll δ (lacks M D i) σ N w h)) := lintegral_mono fun w => by
          refine (mul_le_mul_right (tale_all M hY hσ i hq0 N w h) _).trans ?_
          have h4 : ENNReal.ofReal (tale M D i w h) ≤ ENNReal.ofReal (P / Y ^ 2) := ENNReal.ofReal_le_ofReal (by rw [le_div_iff₀ hY2, mul_comm]; exact hT w)
          calc _ ≤ M.bel h w * (ENNReal.ofReal (past q N * β) + ENNReal.ofReal (∑ l ∈ range N, q l) * (ENNReal.ofReal (P / Y ^ 2) + ENNReal.ofReal κ * M.toll δ (lacks M D i) σ N w h)) := by gcongr
            _ = _ := by ring
      _ = (ENNReal.ofReal (past q N * β) + ENNReal.ofReal (∑ l ∈ range N, q l) * ENNReal.ofReal (P / Y ^ 2)) + ENNReal.ofReal (∑ l ∈ range N, q l) * ENNReal.ofReal κ * ∫⁻ w, M.bel h w * M.toll δ (lacks M D i) σ N w h := by
          rw [lintegral_add_left ((M.bel_meas h).mul_const _), lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul, lintegral_const_mul _ ml]
      _ ≤ (ENNReal.ofReal (past q N * β) + ENNReal.ofReal (∑ l ∈ range N, q l) * ENNReal.ofReal (P / Y ^ 2)) + ENNReal.ofReal (∑ l ∈ range N, q l) * ENNReal.ofReal κ * ENNReal.ofReal B := by gcongr
      _ = _ := by
          rw [← ENNReal.ofReal_mul hS, ← ENNReal.ofReal_mul hS, ← ENNReal.ofReal_mul (mul_nonneg hS hκ0), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
          congr 1; ring
  have h4 : ∑ n ∈ range N, 2 * D.cares i n / A n ≤ B + (past q N * β + (∑ l ∈ range N, q l) * (P / Y ^ 2 + κ * B)) := by
    have h5 : ENNReal.ofReal (∑ n ∈ range N, 2 * D.cares i n / A n) ≤ ENNReal.ofReal (B + (past q N * β + (∑ l ∈ range N, q l) * (P / Y ^ 2 + κ * B))) := by
      rw [ENNReal.ofReal_sum_of_nonneg fun n _ => div_nonneg (mul_nonneg zero_le_two (hw n)) (hA0 n).le, ENNReal.ofReal_add hB (by positivity)]
      have m1 : Measurable fun w => M.bel h w * M.toll δ c1 σ N w h := (M.bel_meas h).mul ((M.toll_meas (δ := δ) p1 hσ N).comp (measurable_id.prodMk measurable_const : Measurable fun w : Vec m => (w, h)))
      calc _ = ∫⁻ w, M.bel h w * ∑ n ∈ range N, ENNReal.ofReal (2 * D.cares i n / A n) := by rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
        _ ≤ ∫⁻ w, (M.bel h w * M.toll δ c1 σ N w h + M.bel h w * M.toll δ c2 σ N w h) := lintegral_mono fun w => by rw [← mul_add]; exact mul_le_mul_right (h1 w) _
        _ = _ := lintegral_add_left m1 _
        _ ≤ _ := add_le_add h2 h3
    exact (ENNReal.ofReal_le_ofReal_iff (by positivity)).1 h5
  have h5 : past q N * β + (∑ l ∈ range N, q l) * (P / Y ^ 2 + κ * B) = ∑ n ∈ range N, D.cares i n / A n := by
    rw [past_sum, sum_mul, sum_mul, ← sum_add_distrib]
    refine sum_congr rfl fun n _ => ?_
    have e : ((N - 1 - n : ℕ) : ℝ) * β + (P / Y ^ 2 + κ * B) = A n := by simp only [hA, hP', hβ, hκ]; field_simp; ring
    have := hA0 n
    calc _ = q n * (((N - 1 - n : ℕ) : ℝ) * β + (P / Y ^ 2 + κ * B)) := by ring
      _ = _ := by rw [e]; simp only [hq]; field_simp
  have h6 : ∑ n ∈ range N, 2 * D.cares i n / A n = 2 * ∑ n ∈ range N, D.cares i n / A n := by rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
  have h7 : run (D.cares i) (Y ^ 2) (fun _ => D.k i * δ i ^ 2) N P' = ∑ n ∈ range N, D.cares i n / A n := by
    rw [run_even]; exact sum_congr rfl fun n _ => by simp only [hA]; rw [div_div_eq_mul_div, mul_div_assoc]
  rw [h7]; rw [h5, h6] at h4; linarith

end Floor

/-! ### The agent beside any other -/

section Ratio
variable {D : Law m} {s δ R L S : Fin m → ℝ}

/-- A plan for one direction by itself, `P` its coverage. -/
noncomputable def one (D : Law m) (s δ : Fin m → ℝ) (Y : ℝ) (i : Fin m) : ℕ → ℕ → ℝ → ℝ
  | 0, _, _ => 0
  | n + 1, J, P => 2 * D.toil i n * (if 0 < J then s i else 0) + D.cares i n * (Y ^ 2 / P) + one D s δ Y i n (J - 1) (P + (δ i ^ 2 + if 0 < J then s i else 0) / 2)

lemma one_cap (i n) : ∀ {J J' : ℕ} (P : ℝ), n ≤ J → n ≤ J' → one D s δ Y i n J P = one D s δ Y i n J' P := by
  induction n with
  | zero => exact fun _ _ _ => rfl
  | succ n ih =>
    intro J J' P h h'
    rw [one, one, ite_eq_left (by omega), ite_eq_left (by omega), ih _ (by omega : n ≤ J - 1) (by omega : n ≤ J' - 1)]

lemma plan_shared (hY : 0 < Y) (hs : ∀ i, 0 ≤ s i) (hS : ∀ i, 0 < S i) (n) : ∀ J {E : Vec m}, (∀ j, 0 ≤ E j) → plan D s δ Y n J E (diagonal fun j => S j.1) = ∑ j, one D s δ Y j.1 n (J j) (Y ^ 2 * (1 / S j.1 + E j)) := by
  induction n with
  | zero => intro J E _; simp [plan, one]
  | succ n ih =>
    intro J E hE
    have hE' : ∀ j : Fin m × Bool, 0 ≤ E j + (δ j.1 ^ 2 + if 0 < J j then s j.1 else 0) / (2 * Y ^ 2) := fun j => by
      have := hE j; have := hs j.1
      have : (0:ℝ) ≤ if 0 < J j then s j.1 else 0 := by split_ifs <;> simp [*]
      positivity
    · rw [plan, ih _ hE', ← sum_add_distrib]
      refine sum_congr rfl fun j _ => ?_
      have h1 : look (diagonal fun j : Fin m × Bool => S j.1) E j j = Y ^ 2 / (Y ^ 2 * (1 / S j.1 + E j)) := by
        have h0 : (diagonal fun j : Fin m × Bool => S j.1)⁻¹ = diagonal fun j : Fin m × Bool => 1 / S j.1 :=
          inv_eq_right_inv (by rw [diagonal_mul_diagonal]; simp [(hS _).ne'])
        have h2 : ∀ j : Fin m × Bool, 1 / S j.1 + E j ≠ 0 := fun j => by have := hS j.1; have := hE j; positivity
        rw [look, h0, diagonal_add, inv_eq_right_inv (B := diagonal fun j : Fin m × Bool => (1 / S j.1 + E j)⁻¹) (by rw [diagonal_mul_diagonal]; simp only [mul_inv_cancel₀ (h2 _), diagonal_one]), diagonal_apply_eq]
        have := h2 j; field_simp
      rw [one, h1]
      congr 2
      field_simp; ring

lemma one_le (hY : 0 < Y) (i) (hs : 0 ≤ s i) {V P₀ : ℝ} (hV : ∀ n, D.cares i n ≤ V) (hP₀ : 0 < P₀) (n) : ∀ (J : ℕ) {P}, P₀ ≤ P →
    one D s δ Y i n J P ≤ J * (2 * D.t i * s i + V * (Y ^ 2 / P₀)) + run (D.cares i) (Y ^ 2) (fun _ => δ i ^ 2 / 2) n (P + J * s i / 2) := by
  have h0 : 0 ≤ V := (D.cares_nonneg i 0).trans (hV 0)
  have ht := D.t_pos i
  induction n with
  | zero => intro J P _; simp only [one, run]; positivity
  | succ n ih =>
    intro J P hP
    have hP0 := hP₀.trans_le hP
    have hw := D.cares_nonneg i n
    rcases Nat.eq_zero_or_pos J with rfl | hJ
    · have h1 := ih 0 (P := P + δ i ^ 2 / 2) (by nlinarith [sq_nonneg (δ i)])
      simp only [one, run, lt_irrefl, ite_false, Nat.cast_zero, zero_mul, zero_div, add_zero, mul_zero, zero_add, Nat.zero_sub] at h1 ⊢
      linarith
    · have h1 := ih (J - 1) (P := P + (δ i ^ 2 + s i) / 2) (by nlinarith [sq_nonneg (δ i)])
      rw [one, run, ite_eq_left hJ]
      rw [Nat.cast_sub hJ, Nat.cast_one] at h1
      rw [show P + (δ i ^ 2 + s i) / 2 + ((J : ℝ) - 1) * s i / 2 = P + J * s i / 2 + δ i ^ 2 / 2 by ring] at h1
      have h2 : D.cares i n * (Y ^ 2 / P) ≤ V * (Y ^ 2 / P₀) := mul_le_mul (hV n) (div_le_div_of_nonneg_left (by positivity) hP₀ hP) (by positivity) h0
      have h3 : 0 ≤ D.cares i n * (Y ^ 2 / (P + J * s i / 2)) := by positivity
      have h4 := mul_le_mul_of_nonneg_right (D.toil_le i n) hs
      linarith

/-- **For one direction some plan loses little more than anyone must**, kicked or not. -/
lemma one_near (hY : 0 < Y) (i) (N) {P₀ P B : ℝ} (hP₀ : 0 < P₀) (hP : 0 < P) (hPk : P ≤ D.k i * P₀) (hs : 0 < s i) (hs1 : Y ^ 2 / P₀ ≤ D.t i ^ 2 * s i) (hs2 : s i ≤ P₀) (hB : 0 ≤ B)
    (h : run (D.cares i) (Y ^ 2) (fun _ => D.k i * δ i ^ 2) N (P + 2 * D.k i ^ 2 / D.t i * B) ≤ B) : ∃ J : ℕ, one D s δ Y i N J P₀ ≤ (6 * D.k i + D.k i ^ 3 / 2) * B := by
  have hk := D.k_ge i; have ht := D.t_pos i
  obtain ⟨V, hV, hV1, -⟩ := D.cares_ok i
  have h0 : 0 ≤ V := (D.cares_nonneg i 0).trans (hV 0)
  set x := D.k i * B / (D.t i * s i) with hx
  have hx0 : 0 ≤ x := by positivity
  refine ⟨⌊x⌋₊, ?_⟩
  have h1 := one_le (D := D) (s := s) (δ := δ) hY i hs.le hV hP₀ N ⌊x⌋₊ le_rfl
  have j1 : (⌊x⌋₊ : ℝ) ≤ x := Nat.floor_le hx0
  have j2 : x < ⌊x⌋₊ + 1 := Nat.lt_floor_add_one x
  have j3 : D.k i * B / D.t i - P₀ ≤ ⌊x⌋₊ * s i := by
    have : x * s i = D.k i * B / D.t i := by rw [hx]; field_simp
    nlinarith
  have h2 : run (D.cares i) (Y ^ 2) (fun _ => δ i ^ 2 / 2) N (P₀ + ⌊x⌋₊ * s i / 2) ≤ 4 * D.k i * run (D.cares i) (Y ^ 2) (fun _ => D.k i * δ i ^ 2) N (P + 2 * D.k i ^ 2 / D.t i * B) := by
    rw [run_even, run_even, mul_sum]
    refine sum_le_sum fun n _ => ?_
    have hw := D.cares_nonneg i n
    set y : ℝ := ((N - 1 - n : ℕ) : ℝ)
    have hy : 0 ≤ y := Nat.cast_nonneg _
    have h3 : P + 2 * D.k i ^ 2 / D.t i * B + y * (D.k i * δ i ^ 2) ≤ 4 * D.k i * (P₀ + ⌊x⌋₊ * s i / 2 + y * (δ i ^ 2 / 2)) := by
      have h4 := mul_le_mul_of_nonneg_left j3 (by positivity : 0 ≤ 2 * D.k i)
      have h5 : 0 ≤ y * (D.k i * δ i ^ 2) := by positivity
      have e : 2 * D.k i ^ 2 / D.t i * B = 2 * D.k i * (D.k i * B / D.t i) := by ring
      rw [e]; nlinarith [mul_pos (by linarith : 0 < D.k i) hP₀]
    have h6 : 0 < P₀ + ⌊x⌋₊ * s i / 2 + y * (δ i ^ 2 / 2) := by positivity
    have h7 : 0 < P + 2 * D.k i ^ 2 / D.t i * B + y * (D.k i * δ i ^ 2) := by positivity
    calc _ ≤ D.cares i n * (4 * D.k i * (Y ^ 2 / (P + 2 * D.k i ^ 2 / D.t i * B + y * (D.k i * δ i ^ 2)))) := by
          refine mul_le_mul_of_nonneg_left ?_ hw
          rw [show 4 * D.k i * (Y ^ 2 / (P + 2 * D.k i ^ 2 / D.t i * B + y * (D.k i * δ i ^ 2))) = 4 * D.k i * Y ^ 2 / (P + 2 * D.k i ^ 2 / D.t i * B + y * (D.k i * δ i ^ 2)) by ring, div_le_div_iff₀ h6 h7]
          nlinarith [mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ Y ^ 2)]
      _ = _ := by ring
  have h3 := mul_le_mul_of_nonneg_left h (by positivity : 0 ≤ 4 * D.k i)
  have h4 : ⌊x⌋₊ * (2 * D.t i * s i + V * (Y ^ 2 / P₀)) ≤ (2 * D.k i + D.k i ^ 3 / 2) * B := by
    have h5 : V * (Y ^ 2 / P₀) ≤ D.k i ^ 2 / (2 * D.t i) * (D.t i ^ 2 * s i) := mul_le_mul hV1 hs1 (by positivity) (by positivity)
    calc _ ≤ x * (2 * D.t i * s i + D.k i ^ 2 / (2 * D.t i) * (D.t i ^ 2 * s i)) := mul_le_mul j1 (by linarith) (by positivity) hx0
      _ = _ := by rw [hx]; field_simp
  linarith

variable (M : Memory m W H Y) {W' H' : Type*} [Fintype W'] [Nonempty W'] [MeasurableSpace H'] (M' : Memory m W' H' Y) {σ' : ℕ → H' → W' → Vec m}

lemma start_fits (hS : ∀ i, 0 < S i) (hR : Room D s δ R L) {h : H} (hC : M.C h = diagonal fun j => S j.1) (hf : Fit M L h) (i) : 0 ≤ L i ∧ s i ≤ Y ^ 2 / S i ∧ 2 * L i ^ 2 ≤ Y ^ 2 / S i := by
  have hL : 0 ≤ L i := (abs_nonneg _).trans (hf.1 (i, true))
  have hi := hS i
  have hk := D.k_ge i
  have h1 := hf.2 (fun j => if j.1 = i then L i else 0) fun j => by
    split_ifs with h
    · rw [h, abs_of_nonneg hL]
    · rw [abs_zero]; exact (abs_nonneg _).trans (hf.1 j)
  rw [hC, diag_form, Fintype.sum_prod_type, sum_eq_single i (fun l _ hl => by simp [hl]) (by simp)] at h1
  simp only [Fintype.sum_bool, ite_true] at h1
  have h2 : 2 * L i ^ 2 ≤ Y ^ 2 / S i := by rw [le_div_iff₀ hi]; linarith
  refine ⟨hL, ?_, h2⟩
  have h3 : √(s i) ≤ L i := by
    have h4 := (hR i).2
    have h5 : L i / D.k i ≤ L i := div_le_self hL hk
    have := D.t_pos i; have := (hR i).1.2; have := (hR i).1.1.1
    have : 0 ≤ D.k i / D.t i * R i := by positivity
    linarith
  have h4 := Real.sq_sqrt (hR i).1.1.2
  nlinarith [Real.sqrt_nonneg (s i), sq_nonneg (L i)]

/-- **Within a constant of any agent, whichever directions are kicked and however many.** From a belief alike in the two directions of each circle, the agent with its full belief loses at most `12 K + K³` times what any other loses that starts from the same belief, in the mean by it, and what lies beyond the bounds on its mean. No log, no width, nothing given before but the reach of a stray. -/
theorem every_k (hY : 0 < Y) (hS : ∀ i, 0 < S i) (hR : Room D s δ R L) (hs : ∀ i, S i / D.t i ^ 2 ≤ s i) {K : ℝ} (hK : ∀ i, D.k i ≤ K) (hσ : ∀ n l, Measurable fun h => σ' n h l) (N)
    {h : H} {h' : H'} (hC : M.C h = diagonal fun j => S j.1) (hC' : M'.C h' = M.C h) (hf : Fit M L h) (hx : ∀ j, |M'.place h' j| ≤ L j.1) :
    ∫⁻ w, M.bel h w * M.toll δ (lack M D) (full M D s δ R N) N w h ≤ ENNReal.ofReal (12 * K + K ^ 3) * (∫⁻ w, M'.bel h' w * M'.toll δ (lack M' D) σ' N w h') + ∫⁻ w, M.bel h w * beyond D R N w := by
  have hY2 : 0 < Y ^ 2 := by positivity
  rcases isEmpty_or_nonempty (Fin m) with hm | ⟨⟨i₀⟩⟩
  · refine (full_loses M hY hR N N h hf).trans (add_le_add_left ?_ _)
    refine (ENNReal.ofReal_le_ofReal (Finset.inf'_le _ (mem_univ fun _ => 0))).trans ?_
    rw [hC, plan_shared hY (fun i => (hR i).1.1.2) hS _ _ (E := 0) fun _ => le_rfl]; simp
  have hK1 : 1 ≤ K := (D.k_ge i₀).trans (hK i₀)
  set B : Fin m → ℝ≥0∞ := fun i => ∫⁻ w, M'.bel h' w * M'.toll δ (lacks M' D i) σ' N w h' with hB
  have e1 : ∫⁻ w, M'.bel h' w * M'.toll δ (lack M' D) σ' N w h' = ∑ i, B i := by
    have mm : ∀ i, Measurable fun w => M'.bel h' w * M'.toll δ (lacks M' D i) σ' N w h' := fun i => (M'.bel_meas h').mul ((M'.toll_meas (δ := δ) (lacks_plain M' i) hσ N).comp (measurable_id.prodMk measurable_const : Measurable fun w : Vec m => (w, h')))
    rw [hB, ← lintegral_finsetSum _ fun i _ => mm i]
    refine lintegral_congr fun w => ?_
    rw [← mul_sum, ← M'.toll_sum univ (lacks_plain M') hσ]; rfl
  rw [e1]
  by_cases hfin : ∃ i, B i = ⊤
  · obtain ⟨i, hi⟩ := hfin
    have : ∑ i, B i = ⊤ := by rw [ENNReal.sum_eq_top]; exact ⟨i, mem_univ i, hi⟩
    rw [this, ENNReal.mul_top (by rw [ne_eq, ENNReal.ofReal_eq_zero, not_le]; positivity), top_add]; exact le_top
  simp only [not_exists] at hfin
  have key : ∀ i, ∃ J : ℕ, one D s δ Y i N J (Y ^ 2 / S i) ≤ (6 * K + K ^ 3 / 2) * (B i).toReal := fun i => by
    have hi := hS i; have ht := D.t_pos i; have hk := D.k_ge i
    obtain ⟨hL, f1, f2⟩ := start_fits M hS hR hC hf i
    have hP : 0 < Y ^ 2 / S i := by positivity
    have tl : ∀ w, Y ^ 2 * tale M' D i w h' ≤ D.k i * (Y ^ 2 / S i) := fun w => by
      obtain ⟨u1, -, u3⟩ := turn_ok i w
      have e2 : turn i w ⬝ᵥ (M'.C h')⁻¹ *ᵥ turn i w = 1 / S i := by
        rw [hC', hC, inv_eq_right_inv (B := diagonal fun j : Fin m × Bool => 1 / S j.1) (by rw [diagonal_mul_diagonal]; simp [(hS _).ne']), diag_form, Fintype.sum_prod_type, sum_eq_single i (fun l _ hl => by simp [u3 (l, true) hl, u3 (l, false) hl]) (by simp), Fintype.sum_bool]
        linear_combination 1 / S i * u1
      have e3 : (M'.place h' ⬝ᵥ turn i w) ^ 2 ≤ Y ^ 2 / S i := by
        rw [turn_dot]
        have h1 := sq_le_sq' (abs_le.1 (hx (i, true))).1 (abs_le.1 (hx (i, true))).2
        have h2 := sq_le_sq' (abs_le.1 (hx (i, false))).1 (abs_le.1 (hx (i, false))).2
        have h3 := sq_nonneg (M'.place h' (i, true) * turn i w (i, false) - M'.place h' (i, false) * turn i w (i, true))
        have h4 : (M'.place h' (i, true) ^ 2 + M'.place h' (i, false) ^ 2) * (turn i w (i, true) ^ 2 + turn i w (i, false) ^ 2) = M'.place h' (i, true) ^ 2 + M'.place h' (i, false) ^ 2 := by rw [u1, mul_one]
        simp only at h1 h2
        nlinarith
      have h4 := mul_le_mul_of_nonneg_left e3 (by linarith : 0 ≤ D.k i - 1)
      rw [tale, e2, mul_add, mul_div_cancel₀ _ hY2.ne']
      have : Y ^ 2 * (1 / S i) = Y ^ 2 / S i := by ring
      rw [this]; linarith
    have h1 := circle_floor M' (D := D) (δ := δ) hY hσ i N h' (P := D.k i * (Y ^ 2 / S i)) (B := (B i).toReal) (by positivity) tl ENNReal.toReal_nonneg (by rw [ENNReal.ofReal_toReal (hfin i)])
    have s0 : 0 < s i := lt_of_lt_of_le (by positivity) (hs i)
    obtain ⟨J, hJ⟩ := one_near (s := s) hY i N hP (by positivity) le_rfl s0 (by rw [div_div_cancel₀ hY2.ne']; exact (div_le_iff₀' (by positivity)).1 (hs i)) f1 ENNReal.toReal_nonneg h1
    refine ⟨J, hJ.trans (mul_le_mul_of_nonneg_right ?_ ENNReal.toReal_nonneg)⟩
    have := hK i; have := pow_le_pow_left₀ (by linarith) (hK i) 3
    linarith
  choose J hJ using key
  refine (full_loses M hY hR N N h hf).trans (add_le_add_left ?_ _)
  have h1 : yet D s δ Y N N (M.C h) ≤ ∑ j : Fin m × Bool, one D s δ Y j.1 N (J j.1) (Y ^ 2 / S j.1) := by
    refine (Finset.inf'_le _ (mem_univ fun j : Fin m × Bool => (⟨min (J j.1) N, by omega⟩ : Fin (N + 1)))).trans_eq ?_
    rw [hC, plan_shared hY (fun i => (hR i).1.1.2) hS _ _ (E := 0) fun _ => le_rfl]
    refine sum_congr rfl fun j _ => ?_
    rw [Pi.zero_apply, add_zero, mul_one_div]
    rcases le_total (J j.1) N with hh | hh
    · simp only [min_eq_left hh]
    · simp only [min_eq_right hh]; exact one_cap _ _ _ le_rfl hh
  have h2 : ∑ j : Fin m × Bool, one D s δ Y j.1 N (J j.1) (Y ^ 2 / S j.1) ≤ (12 * K + K ^ 3) * ∑ i, (B i).toReal := by
    rw [Fintype.sum_prod_type, mul_sum]
    refine sum_le_sum fun i _ => ?_
    rw [Fintype.sum_bool]; have := hJ i; simp only; linarith
  have h3 : (∑ i, B i) = ENNReal.ofReal (∑ i, (B i).toReal) := by
    rw [ENNReal.ofReal_sum_of_nonneg fun _ _ => ENNReal.toReal_nonneg]; exact sum_congr rfl fun i _ => (ENNReal.ofReal_toReal (hfin i)).symm
  rw [h3, ← ENNReal.ofReal_mul (by positivity)]
  exact ENNReal.ofReal_le_ofReal (h1.trans h2)

/-! ### How much that is -/

/-- A direction the kicks show costs a log, with no stray planned; -/
lemma one_shown (hY : 0 < Y) (i) (hs : 0 ≤ s i) (hδ : δ i ≠ 0) (N) {P : ℝ} (hP : 0 < P) :
    one D s δ Y i N 0 P ≤ D.k i ^ 2 / (2 * D.t i) * (Y ^ 2 / P + 2 * Y ^ 2 / δ i ^ 2 * Real.log (1 + N * δ i ^ 2 / (2 * P))) := by
  have ht := D.t_pos i; have hk := D.k_ge i
  obtain ⟨V, hV, hV1, -⟩ := D.cares_ok i
  have h1 := one_le (D := D) (s := s) (δ := δ) hY i hs hV hP N 0 le_rfl
  simp only [Nat.cast_zero, zero_mul, zero_div, add_zero, zero_add] at h1
  have hV' := fun n => (hV n).trans hV1
  have hd : 0 < δ i ^ 2 / 2 := by positivity
  have h2 : run (D.cares i) (Y ^ 2) (fun _ => δ i ^ 2 / 2) N P ≤ D.k i ^ 2 / (2 * D.t i) * run (fun _ => 1) (Y ^ 2) (fun _ => δ i ^ 2 / 2) N P := by
    rw [run_even, run_even, mul_sum]
    refine sum_le_sum fun n _ => ?_
    rw [one_mul]; exact mul_le_mul_of_nonneg_right (hV' n) (by positivity)
  have h3 := (run_log (r := Y ^ 2) (by positivity) hd N hP).2
  refine h1.trans (h2.trans (mul_le_mul_of_nonneg_left (h3.trans_eq ?_) (by positivity)))
  congr 1
  rw [show Y ^ 2 / (δ i ^ 2 / 2) = 2 * Y ^ 2 / δ i ^ 2 by field_simp, show (N : ℝ) * (δ i ^ 2 / 2) / P = N * δ i ^ 2 / (2 * P) by field_simp]

/-- and one nothing shows costs `Y √N`, by strays enough. -/
lemma one_still (hY : 0 < Y) (i) (hs : 0 < s i) {P : ℝ} (hP : 0 < P) (hs1 : Y ^ 2 / P ≤ D.t i ^ 2 * s i) (N) :
    ∃ J : ℕ, one D s δ Y i N J P ≤ (2 + 3 / 2 * D.k i ^ 2) * (Y * √N) + (2 + D.k i ^ 2 / 2) * (D.t i * s i) := by
  have ht := D.t_pos i; have hk := D.k_ge i
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · exact ⟨0, by simp only [one, Nat.cast_zero, Real.sqrt_zero, mul_zero, zero_add]; positivity⟩
  obtain ⟨V, hV, hV1, -⟩ := D.cares_ok i
  have h0 : 0 ≤ V := (D.cares_nonneg i 0).trans (hV 0)
  have hN' : (0:ℝ) < √N := Real.sqrt_pos.2 (by exact_mod_cast hN)
  have hN2 : √(N:ℝ) * √N = N := Real.mul_self_sqrt (Nat.cast_nonneg _)
  set x := Y * √N / (D.t i * s i) with hx
  have hx0 : 0 < x := by positivity
  refine ⟨⌈x⌉₊, (one_le (D := D) (s := s) (δ := δ) hY i hs.le hV hP N ⌈x⌉₊ le_rfl).trans ?_⟩
  have j1 : (⌈x⌉₊ : ℝ) ≤ x + 1 := (Nat.ceil_lt_add_one hx0.le).le
  have j2 : x ≤ ⌈x⌉₊ := Nat.le_ceil x
  have h5 : V * (Y ^ 2 / P) ≤ D.k i ^ 2 / (2 * D.t i) * (D.t i ^ 2 * s i) := mul_le_mul hV1 hs1 (by positivity) (by positivity)
  have h6 : ⌈x⌉₊ * (2 * D.t i * s i + V * (Y ^ 2 / P)) ≤ (2 + D.k i ^ 2 / 2) * (Y * √N) + (2 + D.k i ^ 2 / 2) * (D.t i * s i) := by
    calc _ ≤ (x + 1) * (2 * D.t i * s i + D.k i ^ 2 / (2 * D.t i) * (D.t i ^ 2 * s i)) := mul_le_mul j1 (by linarith) (by positivity) (by positivity)
      _ = _ := by rw [hx]; field_simp
  have h7 : run (D.cares i) (Y ^ 2) (fun _ => δ i ^ 2 / 2) N (P + ⌈x⌉₊ * s i / 2) ≤ D.k i ^ 2 * (Y * √N) := by
    have e : x * s i / 2 = Y * √N / (2 * D.t i) := by rw [hx]; field_simp
    have e1 : Y * √N / (2 * D.t i) ≤ P + ⌈x⌉₊ * s i / 2 := by rw [← e]; nlinarith
    rw [run_even]
    calc _ ≤ ∑ n ∈ range N, D.k i ^ 2 / (2 * D.t i) * (Y ^ 2 / (Y * √N / (2 * D.t i))) := sum_le_sum fun n _ => by
          refine mul_le_mul ((hV n).trans hV1) (div_le_div_of_nonneg_left (by positivity) (by positivity) (e1.trans ?_)) (by positivity) (by positivity)
          exact le_add_of_nonneg_right (by positivity)
      _ = D.k i ^ 2 * (Y * √N) := by
          rw [sum_const, card_range, nsmul_eq_mul]
          nth_rw 1 [← hN2]; field_simp
  linarith

open Classical in
/-- **`k` of `d`, in numbers**: what the shown directions add is their log, and what the others add is `√N` each. How many are shown doesn't touch what the others cost. -/
theorem k_of_d (hY : 0 < Y) (hS : ∀ i, 0 < S i) (hR : Room D s δ R L) (hs : ∀ i, S i / D.t i ^ 2 ≤ s i) (N) {h : H} (hC : M.C h = diagonal fun j => S j.1) (hf : Fit M L h) (shown : Finset (Fin m)) (hδ : ∀ i ∈ shown, δ i ≠ 0) :
    ∫⁻ w, M.bel h w * M.toll δ (lack M D) (full M D s δ R N) N w h ≤ ENNReal.ofReal (∑ i ∈ shown, D.k i ^ 2 / D.t i * (S i + 2 * Y ^ 2 / δ i ^ 2 * Real.log (1 + N * (S i * δ i ^ 2) / (2 * Y ^ 2)))
      + ∑ i ∈ shownᶜ, ((4 + 3 * D.k i ^ 2) * (Y * √N) + (4 + D.k i ^ 2) * (D.t i * s i))) + ∫⁻ w, M.bel h w * beyond D R N w := by
  have hY2 : 0 < Y ^ 2 := by positivity
  have hP : ∀ i, 0 < Y ^ 2 / S i := fun i => by have := hS i; positivity
  have hs0 : ∀ i, 0 < s i := fun i => lt_of_lt_of_le (by have := hS i; have := D.t_pos i; positivity) (hs i)
  have still := fun i => one_still (D := D) (s := s) (δ := δ) hY i (hs0 i) (hP i) (by rw [div_div_cancel₀ hY2.ne']; exact (div_le_iff₀' (by have := D.t_pos i; positivity)).1 (hs i)) N
  choose J hJ using still
  refine (full_loses M hY hR N N h hf).trans (add_le_add_left (ENNReal.ofReal_le_ofReal ?_) _)
  let J' : Fin m → ℕ := fun i => if i ∈ shown then 0 else J i
  have h1 : yet D s δ Y N N (M.C h) ≤ ∑ j : Fin m × Bool, one D s δ Y j.1 N (J' j.1) (Y ^ 2 / S j.1) := by
    refine (Finset.inf'_le _ (mem_univ fun j : Fin m × Bool => (⟨min (J' j.1) N, by omega⟩ : Fin (N + 1)))).trans_eq ?_
    rw [hC, plan_shared hY (fun i => (hR i).1.1.2) hS _ _ (E := 0) fun _ => le_rfl]
    refine sum_congr rfl fun j _ => ?_
    rw [Pi.zero_apply, add_zero, mul_one_div]
    rcases le_total (J' j.1) N with hh | hh
    · simp only [min_eq_left hh]
    · simp only [min_eq_right hh]; exact one_cap _ _ _ le_rfl hh
  refine h1.trans ?_
  rw [Fintype.sum_prod_type, ← sum_add_sum_compl shown]
  refine add_le_add (sum_le_sum fun i hi => ?_) (sum_le_sum fun i hi => ?_)
  · have h2 := one_shown (D := D) (s := s) hY i (hs0 i).le (hδ i hi) N (hP i)
    have h3 := hS i
    simp only [Fintype.sum_bool, J', hi, ite_true]
    refine (add_le_add h2 h2).trans_eq ?_
    rw [div_div_cancel₀ hY2.ne', show (N : ℝ) * δ i ^ 2 / (2 * (Y ^ 2 / S i)) = N * (S i * δ i ^ 2) / (2 * Y ^ 2) by field_simp]
    ring
  · have hi' := mem_compl.1 hi
    simp only [Fintype.sum_bool, J', hi', ite_false]
    linarith [hJ i]

end Ratio

/-! ### Honest in the mean, and a record that is -/

section Honest
variable (M : Memory m W H Y) {δ : Fin m → ℝ} {σ : ℕ → H → W → Vec m}

/-- **What the mean has wrong over a life is what the filter says, exactly**, in every direction and with any weights, whatever the acts were and whoever chose them. So nothing has to be made wider for acts that were chosen on the record. -/
theorem honest (hY : 0 < Y) (hσ : ∀ n l, Measurable fun h => σ n h l) (x : Vec m) (q : ℕ → ℝ) (N h) :
    ∫⁻ w, M.bel h w * M.toll δ (fun n w h _ => ENNReal.ofReal (q n) * ENNReal.ofReal ((x ⬝ᵥ w - x ⬝ᵥ M.mean h) ^ 2)) σ N w h = ∫⁻ w, M.bel h w * M.toll δ (fun n _ h _ => ENNReal.ofReal (q n) * ENNReal.ofReal (x ⬝ᵥ M.C h *ᵥ x)) σ N w h := by
  have p1 : Memory.Plain fun n w h (_ : Vec m) => ENNReal.ofReal (q n) * ENNReal.ofReal ((x ⬝ᵥ w - x ⬝ᵥ M.mean h) ^ 2) := fun n =>
    ((((meas_dot measurable_const measurable_fst.fst).sub (meas_dot measurable_const (M.mmean.comp measurable_fst.snd))).pow_const 2).ennreal_ofReal).const_mul _
  have p2 : Memory.Plain fun n (_ : Vec m) h (_ : Vec m) => ENNReal.ofReal (q n) * ENNReal.ofReal (x ⬝ᵥ M.C h *ᵥ x) := fun n =>
    ((meas_dot measurable_const (meas_mulVec (M.mC.comp measurable_fst.snd) measurable_const)).ennreal_ofReal).const_mul _
  have e : ∀ n h, ∫⁻ w, M.bel h w * (ENNReal.ofReal (q n) * ENNReal.ofReal ((x ⬝ᵥ w - x ⬝ᵥ M.mean h) ^ 2)) = ∫⁻ w, M.bel h w * (ENNReal.ofReal (q n) * ENNReal.ofReal (x ⬝ᵥ M.C h *ᵥ x)) := fun n h => by
    have h1 := M.square hY h x (x ⬝ᵥ M.mean h)
    rw [sub_self, zero_pow two_ne_zero, zero_add] at h1
    have mm : Measurable fun w : Vec m => M.bel h w * ENNReal.ofReal ((x ⬝ᵥ w - x ⬝ᵥ M.mean h) ^ 2) := (M.bel_meas h).mul (((meas_dot measurable_const measurable_id).sub_const _).pow_const 2).ennreal_ofReal
    rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul, ← h1, ← lintegral_const_mul _ mm]
    exact lintegral_congr fun w => by ring
  exact le_antisymm (M.no_more hY p1 p2 hσ (fun n h _ => (e n h).le) N h) (M.no_more hY p2 p1 hσ (fun n h _ => (e n h).ge) N h)

/-- The least such record: the place and the filter. -/
noncomputable def own (m : ℕ) (hY : 0 < Y) : Memory m Unit (Vec m × {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ // C.PosDef} × Vec m) Y where
  place h := h.1
  C h := h.2.1.1
  mean h := h.2.2
  nx h _ z y := (z, ⟨Belief.stepP (Y ^ 2) z h.2.1.1, Belief.stepP_posDef (by positivity) h.2.1.2⟩, h.2.2 + (y - z ⬝ᵥ h.2.2) • Belief.gain (Y ^ 2) h.2.1.1 z)
  pos h := h.2.1.2
  mplace := measurable_fst
  mC := measurable_subtypeVal.comp measurable_snd.fst
  mmean := measurable_snd.snd
  mnx _ := by
    have hz : Measurable fun p : (Vec m × {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ // C.PosDef} × Vec m) × Vec m × ℝ => p.2.1 := measurable_snd.fst
    have hC : Measurable fun p : (Vec m × {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ // C.PosDef} × Vec m) × Vec m × ℝ => p.1.2.1.1 := measurable_subtypeVal.comp measurable_fst.snd.fst
    have hμ : Measurable fun p : (Vec m × {C : Matrix (Fin m × Bool) (Fin m × Bool) ℝ // C.PosDef} × Vec m) × Vec m × ℝ => p.1.2.2 := measurable_fst.snd.snd
    refine hz.prodMk ((Measurable.subtype_mk (stepP_meas hz hC)).prodMk (hμ.add (Measurable.of_eval fun j => ?_)))
    exact (measurable_snd.snd.sub (meas_dot hz hμ)).mul (meas_gain (Y ^ 2) hC hz j)
  place_nx _ _ _ _ := rfl
  C_nx _ _ _ _ := rfl
  mean_nx _ _ _ _ := rfl

/-- A start that is as `every_k` asks, for `Y` large enough by the reach of the body. -/
lemma start_ok {S L : Fin m → ℝ} (hS : ∀ i, 0 ≤ S i) {h : H} (hC : M.C h = diagonal fun j => S j.1) (hx : ∀ j, |M.place h j| ≤ L j.1) (hL : 2 * ∑ i, S i * L i ^ 2 ≤ Y ^ 2) : Fit M L h := by
  refine ⟨hx, fun z hz => ?_⟩
  rw [hC, diag_form]
  refine le_trans ?_ hL
  rw [Fintype.sum_prod_type, mul_sum]
  refine sum_le_sum fun i _ => ?_
  have h1 := sq_le_sq' (abs_le.1 (hz (i, true))).1 (abs_le.1 (hz (i, true))).2
  have h2 := sq_le_sq' (abs_le.1 (hz (i, false))).1 (abs_le.1 (hz (i, false))).2
  rw [Fintype.sum_bool]
  nlinarith [mul_le_mul_of_nonneg_left h1 (hS i), mul_le_mul_of_nonneg_left h2 (hS i)]

/-- What lies outside of bounds, squared, is as good as nothing a few widths out. -/
lemma out_pt {R l : ℝ} (hR : 0 ≤ R) (hl : 0 < l) (x : ℝ) : (x - clip R x) ^ 2 ≤ 2 / l ^ 2 * Real.exp (-(l * R)) * (Real.exp (l * x) + Real.exp (-l * x)) := by
  have key : ∀ y, 0 ≤ y → y ^ 2 ≤ 2 / l ^ 2 * Real.exp (l * y) := fun y hy => by
    have h1 := Real.quadratic_le_exp_of_nonneg (mul_nonneg hl.le hy)
    have h2 : (l * y) ^ 2 / 2 ≤ Real.exp (l * y) := by nlinarith [mul_nonneg hl.le hy]
    calc y ^ 2 = 2 / l ^ 2 * ((l * y) ^ 2 / 2) := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left h2 (by positivity)
  have e1 : 2 / l ^ 2 * Real.exp (-(l * R)) * (Real.exp (l * x) + Real.exp (-l * x)) = 2 / l ^ 2 * Real.exp (l * (x - R)) + 2 / l ^ 2 * Real.exp (l * (-x - R)) := by
    rw [mul_assoc, mul_add, ← Real.exp_add, ← Real.exp_add, mul_add]; ring_nf
  rw [e1]
  have p1 : 0 ≤ 2 / l ^ 2 * Real.exp (l * (x - R)) := by positivity
  have p2 : 0 ≤ 2 / l ^ 2 * Real.exp (l * (-x - R)) := by positivity
  unfold clip
  rcases le_total R x with h | h
  · rw [min_eq_left h, max_eq_right (by linarith)]
    linarith [key (x - R) (by linarith)]
  · rw [min_eq_right h]
    rcases le_total (-R) x with h1 | h1
    · rw [max_eq_right h1, sub_self]; nlinarith
    · rw [max_eq_left h1]
      have := key (-x - R) (by linarith)
      nlinarith

lemma out_small {h : H} (j : Fin m × Bool) (h0 : M.mean h j = 0) {R : ℝ} (hR : 0 < R) : ∫⁻ w, M.bel h w * ENNReal.ofReal ((w j - clip R (w j)) ^ 2) ≤ ENNReal.ofReal (4 * M.C h j j ^ 2 / R ^ 2 * Real.exp (-(R ^ 2 / (2 * M.C h j j)))) := by
  have hS : 0 < M.C h j j := by rw [entry (M.C h) j]; exact (by simpa using (M.pos h).dotProduct_mulVec_pos (x := (Pi.single j 1 : Vec m)) (by intro hh; simpa using congrFun hh j))
  set S := M.C h j j with hSd
  set l := R / S with hl
  have hl0 : 0 < l := by positivity
  have t1 := tilt_integral (M.pos h) (M.mean h) (Pi.single j 1) l
  have t2 := tilt_integral (M.pos h) (M.mean h) (Pi.single j 1) (-l)
  rw [← entry (M.C h) j, ← hSd] at t1 t2
  simp only [single_dotProduct, one_mul, h0, mul_zero, zero_add] at t1 t2
  have i3 := (t1.1.add t2.1).const_mul (2 / l ^ 2 * Real.exp (-(l * R)))
  simp only [Pi.add_apply] at i3
  calc _ ≤ ∫⁻ w, ENNReal.ofReal (2 / l ^ 2 * Real.exp (-(l * R)) * (Belief.normalVec (M.C h) (M.mean h) w * Real.exp (l * w j) + Belief.normalVec (M.C h) (M.mean h) w * Real.exp (-l * w j))) := lintegral_mono fun w => by
        rw [Memory.bel, ← ENNReal.ofReal_mul (normalVec_nonneg _ _ _)]
        refine ENNReal.ofReal_le_ofReal ?_
        refine (mul_le_mul_of_nonneg_left (out_pt hR.le hl0 (w j)) (normalVec_nonneg _ _ _)).trans_eq ?_
        ring
    _ = ENNReal.ofReal (2 / l ^ 2 * Real.exp (-(l * R)) * (Real.exp (l ^ 2 / 2 * S) + Real.exp ((-l) ^ 2 / 2 * S))) := by
        have hn : ∀ w, 0 ≤ 2 / l ^ 2 * Real.exp (-(l * R)) * (Belief.normalVec (M.C h) (M.mean h) w * Real.exp (l * w j) + Belief.normalVec (M.C h) (M.mean h) w * Real.exp (-l * w j)) := fun w => by
          have := normalVec_nonneg (M.C h) (M.mean h) w; positivity
        rw [← ofReal_integral_eq_lintegral_ofReal i3 (Filter.Eventually.of_forall hn), integral_const_mul]
        congr 2
        have := integral_add t1.1 t2.1
        rw [t1.2, t2.2] at this; exact this
    _ = _ := by
        congr 1
        rw [neg_sq, ← two_mul, show 2 / l ^ 2 * Real.exp (-(l * R)) * (2 * Real.exp (l ^ 2 / 2 * S)) = 4 / l ^ 2 * (Real.exp (-(l * R)) * Real.exp (l ^ 2 / 2 * S)) by ring, ← Real.exp_add]
        have e1 : -(l * R) + l ^ 2 / 2 * S = -(R ^ 2 / (2 * S)) := by rw [hl]; field_simp; ring
        rw [e1, hl]; congr 1; field_simp

/-- **What the bounds on the mean cost is a constant** for `R² = 2 S log N`, all acts together. -/
theorem beyond_small {D : Law m} {R S : Fin m → ℝ} {h : H} (hμ : M.mean h = 0) (hS : ∀ i, 0 < S i) (hC : M.C h = diagonal fun j => S j.1) (hR : ∀ i, 0 < R i) {N : ℕ} (hN : 0 < N) (hRN : ∀ i, 2 * S i * Real.log N ≤ R i ^ 2) :
    ∫⁻ w, M.bel h w * beyond D R N w ≤ ENNReal.ofReal (∑ i, 8 * D.k i ^ 2 / D.t i * (S i ^ 2 / R i ^ 2)) := by
  set b : ℝ := ∑ i, 8 * D.k i ^ 2 / D.t i * (S i ^ 2 / R i ^ 2) with hb
  have hb0 : 0 ≤ b := sum_nonneg fun i _ => by have := D.t_pos i; positivity
  have hN0 : (0:ℝ) < N := by exact_mod_cast hN
  have one : ∀ n, ∫⁻ w, M.bel h w * far D R n w ≤ ENNReal.ofReal (b / N) := fun n => by
    have mm : ∀ j : Fin m × Bool, Measurable fun w : Vec m => M.bel h w * ENNReal.ofReal ((w j - clip (R j.1) (w j)) ^ 2) := fun j => (M.bel_meas h).mul (out_meas _ j)
    have e : ∀ w, M.bel h w * far D R n w = ∑ j : Fin m × Bool, ENNReal.ofReal (2 * D.cares j.1 n) * (M.bel h w * ENNReal.ofReal ((w j - clip (R j.1) (w j)) ^ 2)) := fun w => by
      rw [far, mul_sum]; exact sum_congr rfl fun j _ => by ring
    simp only [e]
    rw [lintegral_finsetSum _ fun j _ => (mm j).const_mul _]
    have h1 : ∀ j : Fin m × Bool, ∫⁻ w, ENNReal.ofReal (2 * D.cares j.1 n) * (M.bel h w * ENNReal.ofReal ((w j - clip (R j.1) (w j)) ^ 2)) ≤ ENNReal.ofReal (4 * D.k j.1 ^ 2 / D.t j.1 * (S j.1 ^ 2 / R j.1 ^ 2) / N) := fun j => by
      rw [lintegral_const_mul _ (mm j)]
      refine (mul_le_mul_right (out_small M j (by rw [hμ]; rfl) (hR j.1)) _).trans ?_
      have hw := D.cares_nonneg j.1 n
      rw [← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      have hj := hS j.1; have ht := D.t_pos j.1
      rw [hC, diagonal_apply_eq]
      have h2 : Real.exp (-(R j.1 ^ 2 / (2 * S j.1))) ≤ 1 / N := by
        rw [Real.exp_neg, ← one_div]
        refine one_div_le_one_div_of_le hN0 ?_
        rw [← Real.log_le_iff_le_exp hN0, le_div_iff₀ (by positivity)]; linarith [hRN j.1]
      obtain ⟨V, hV, hV1, -⟩ := D.cares_ok j.1
      have h3 : 2 * D.cares j.1 n ≤ D.k j.1 ^ 2 / D.t j.1 := by
        have := (hV n).trans hV1
        have e : D.k j.1 ^ 2 / D.t j.1 = 2 * (D.k j.1 ^ 2 / (2 * D.t j.1)) := by field_simp
        rw [e]; linarith
      calc _ ≤ D.k j.1 ^ 2 / D.t j.1 * (4 * S j.1 ^ 2 / R j.1 ^ 2 * (1 / N)) := mul_le_mul h3 (mul_le_mul_of_nonneg_left h2 (by positivity)) (by positivity) (by positivity)
        _ = _ := by ring
    refine (sum_le_sum fun j _ => h1 j).trans_eq ?_
    rw [← ENNReal.ofReal_sum_of_nonneg fun j _ => by have := D.t_pos j.1; positivity, Fintype.sum_prod_type]
    congr 1
    rw [hb, sum_div]
    exact sum_congr rfl fun i _ => by rw [Fintype.sum_bool]; ring
  have all : ∀ n : ℕ, ∫⁻ w, M.bel h w * beyond D R n w ≤ n * ENNReal.ofReal (b / N) := fun n => by
    induction n with
    | zero => simp [beyond]
    | succ n ih =>
      simp only [beyond, mul_add]
      have mf : Measurable fun w => M.bel h w * far D R n w := (M.bel_meas h).mul (far_meas n)
      rw [lintegral_add_left mf]
      push_cast; rw [add_mul, one_mul, add_comm]; exact add_le_add ih (one n)
  refine (all N).trans_eq ?_
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul hN0.le, mul_div_cancel₀ _ hN0.ne']

variable {W' H' : Type*} [Fintype W'] [Nonempty W'] [MeasurableSpace H'] (M' : Memory m W' H' Y) {σ' : ℕ → H' → W' → Vec m} {D : Law m} {s R L S : Fin m → ℝ}

/-- **Whichever directions are shown**, from a mean of 0 and with `R² ≥ 2 S log N`: against any agent, -/
theorem against_any (hY : 0 < Y) (hS : ∀ i, 0 < S i) (hR : Room D s δ R L) (hR0 : ∀ i, 0 < R i) (hs : ∀ i, S i / D.t i ^ 2 ≤ s i) {K : ℝ} (hK : ∀ i, D.k i ≤ K) (hσ : ∀ n l, Measurable fun h => σ' n h l) {N : ℕ} (hN : 0 < N) (hRN : ∀ i, 2 * S i * Real.log N ≤ R i ^ 2)
    {h : H} {h' : H'} (hμ : M.mean h = 0) (hC : M.C h = diagonal fun j => S j.1) (hC' : M'.C h' = M.C h) (hf : Fit M L h) (hx : ∀ j, |M'.place h' j| ≤ L j.1) :
    ∫⁻ w, M.bel h w * M.toll δ (lack M D) (full M D s δ R N) N w h ≤ ENNReal.ofReal (12 * K + K ^ 3) * (∫⁻ w, M'.bel h' w * M'.toll δ (lack M' D) σ' N w h') + ENNReal.ofReal (∑ i, 8 * D.k i ^ 2 / D.t i * (S i ^ 2 / R i ^ 2)) :=
  (every_k M M' hY hS hR hs hK hσ N hC hC' hf hx).trans (add_le_add_right (beyond_small M hμ hS hC hR0 hN hRN) _)

/-- **and as numbers**: a log for each circle that is shown, `Y √N` for each that isn't, and nothing in either that depends on how many there are of the other kind. -/
theorem by_direction (hY : 0 < Y) (hS : ∀ i, 0 < S i) (hR : Room D s δ R L) (hR0 : ∀ i, 0 < R i) (hs : ∀ i, S i / D.t i ^ 2 ≤ s i) {N : ℕ} (hN : 0 < N) (hRN : ∀ i, 2 * S i * Real.log N ≤ R i ^ 2)
    {h : H} (hμ : M.mean h = 0) (hC : M.C h = diagonal fun j => S j.1) (hf : Fit M L h) (shown : Finset (Fin m)) (hδ : ∀ i ∈ shown, δ i ≠ 0) :
    ∫⁻ w, M.bel h w * M.toll δ (lack M D) (full M D s δ R N) N w h ≤ ENNReal.ofReal (∑ i ∈ shown, D.k i ^ 2 / D.t i * (S i + 2 * Y ^ 2 / δ i ^ 2 * Real.log (1 + N * (S i * δ i ^ 2) / (2 * Y ^ 2)))
      + ∑ i ∈ shownᶜ, ((4 + 3 * D.k i ^ 2) * (Y * √N) + (4 + D.k i ^ 2) * (D.t i * s i))) + ENNReal.ofReal (∑ i, 8 * D.k i ^ 2 / D.t i * (S i ^ 2 / R i ^ 2)) :=
  (k_of_d M hY hS hR hs N hC hf shown hδ).trans (add_le_add_right (beyond_small M hμ hS hC hR0 hN hRN) _)
end Honest

/-! ### The simple form -/

section Simple
variable {q c r s f P : ℝ}

/-- The price at first sight, one direction by itself: acts left times what a stray now takes off the loss of an act. It strays where that is more than the stray costs. -/
def Asks (q c r s n P : ℝ) : Prop := q * s < n * (c * (r / P - r / (P + s)))

lemma asks_iff (hs : 0 < s) (hP : 0 < P) {n : ℝ} : Asks q c r s n P ↔ q * (P * (P + s)) < n * c * r := by
  have h : n * (c * (r / P - r / (P + s))) = n * c * r / (P * (P + s)) * s := by field_simp; ring
  rw [Asks, h, mul_lt_mul_iff_left₀ hs, lt_div_iff₀ (by positivity)]

open Classical in
/-- Its coverage after `j` acts of a life of `N`, `f` coming anyhow. -/
noncomputable def eager (q c r s f : ℝ) (N : ℕ) (P : ℝ) : ℕ → ℝ
  | 0 => P
  | j + 1 => eager q c r s f N P j + (if Asks q c r s (N - j) (eager q c r s f N P j) then s else 0) + f

lemma eager_in (hs : 0 ≤ s) (N) (j : ℕ) : P + j * f ≤ eager q c r s f N P j ∧ eager q c r s f N P j ≤ P + j * (s + f) := by
  induction j with
  | zero => simp [eager]
  | succ j ih =>
    simp only [eager]; push_cast
    split_ifs <;> constructor <;> nlinarith [ih.1, ih.2]

/-- Where nothing comes by itself it is right: it stops at a coverage of about `√(n c r / q)`, as `U` does (`LinearBody.U_size`), -/
lemma eager_stops (hs : 0 < s) (hP : 0 < P) {n : ℝ} (hn : 0 ≤ n * c * r) (h : √(n * c * r / q) ≤ P) (hq : 0 < q) : ¬ Asks q c r s n P := by
  rw [asks_iff hs hP, not_lt]
  have h1 := Real.sq_sqrt (div_nonneg hn hq.le)
  have h2 := pow_le_pow_left₀ (Real.sqrt_nonneg _) h 2
  rw [h1, div_le_iff₀ hq] at h2
  nlinarith [mul_pos hP hs]

/-- **and where living shows enough it is wrong**: it asks just as long, less what living has shown meanwhile, though no stray is worth its cost (`LinearBody.quiet`: none if `k² Y² < t² P δ²`). `J` strays, `J (s + f)` as far as about `√(N c r / (2 q))`, whatever `f`: so it pays about `s / (s + f) √N` where a log is owed. -/
theorem eager_errs (hq : 0 ≤ q) (hs : 0 < s) (hf : 0 ≤ f) (hP : 0 < P) (hcr : 0 ≤ c * r) {N J : ℕ} (h : q * (P + J * (s + f)) ^ 2 < (N - J) * (c * r)) (j : ℕ) (hj : j < J) : Asks q c r s (N - j) (eager q c r s f N P j) := by
  obtain ⟨h1, h2⟩ := eager_in (q := q) (c := c) (r := r) (P := P) hs.le N j
  have h0 : 0 < eager q c r s f N P j := lt_of_lt_of_le (by positivity) h1
  have hj' : (j : ℝ) + 1 ≤ J := by exact_mod_cast hj
  rw [asks_iff hs h0]
  have h3 : eager q c r s f N P j + s ≤ P + J * (s + f) := by nlinarith
  calc _ ≤ q * (P + J * (s + f)) ^ 2 := by
        refine mul_le_mul_of_nonneg_left ?_ hq
        rw [sq]; exact mul_le_mul (by linarith) h3 (by linarith) (by linarith)
    _ < _ := h
    _ ≤ (N - j) * (c * r) := mul_le_mul_of_nonneg_right (by linarith) hcr
    _ = _ := by ring
end Simple
end FullBelief
end Bamdp

#print axioms Bamdp.FullBelief.Memory.bayes
#print axioms Bamdp.FullBelief.Memory.no_more
#print axioms Bamdp.FullBelief.honest
#print axioms Bamdp.FullBelief.full_loses
#print axioms Bamdp.FullBelief.circle_floor
#print axioms Bamdp.FullBelief.against_any
#print axioms Bamdp.FullBelief.by_direction
#print axioms Bamdp.FullBelief.own
#print axioms Bamdp.FullBelief.start_ok
#print axioms Bamdp.FullBelief.eager_stops
#print axioms Bamdp.FullBelief.eager_errs
