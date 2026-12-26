import BamdpHonestErase

/-!
# The plain sum held whole, and a mean that isn't lived by while it is written

**In short.** `HonestErase.fooled`: a held mean that is asked by while it is written may go wrong without end. Two ways out.

*Hold the plain sum of the answers whole*, and only the certainty as a sketch, `G' ≤ G ≤ G' + s J`. That can't be fooled: on every record, whatever
the asks hung on, the loss is at most the exact filter's doubt and one bias, and the bias is at most `tr D` times the square of the exact mean. No factor for the noise, no logarithm. But read
through the upper bracket with a `J` that reaches every direction it FORGETS what matters (the sum itself hasn't: `same_store` in `review/untilwrong/UntilWrongWholeSum.lean`): `s` must cover all that was told and isn't in a key, also of what doesn't count, and only grows. So one key told once and then left for
long is lost for good, while the plain erase of `HonestErase` keeps it at no cost.

*Live by one mean and write another.* For a stage of `2 ^ e` days the agent lives by a mean that stands still, and writes a second one anew from the first
belief, by the plain erase. At the end the second takes the place of the first. Then the ways lived, and all they tell, may hang on the mean lived by, and so on all older answers,
in any way at all: the written mean comes out true within `1 + d` times what is held. A whole life costs at most `(1 + d) (7 V* + 2 N tail)` and the slack, `V*` any agent on its whole record.
So nothing has to be held whole. What `fooled` needs is that how much goes in, and what is let go, hangs on the answers. A second mean is one cure; to read pairs of ways by their difference is a cheaper one, with one mean and no factor (`one_mean`, `beside_by_one` in the review).

`L₀`: certainty at first, `G`: told, `D`: what errors cost, `lies D L₀ G = tr D (L₀ + G)⁻¹`, `v` less the first mean where the sum `b` is read.

*1. The whole sum*
* `bias`, `bias_le`: read through any `M ≥ L₀ + G`, the mean is off the exact one by `M⁻¹ B a`, `B = M - L₀ - G`; no chance in it.
* `by_record`, `whole`: so on each record the loss is at most `lies D L₀ G + tr D M⁻¹ * s * (a ⬝ J a)`, `a` the exact mean. `whole_safe`: `s * tr D M⁻¹ ≤ tr D` for `J = 1`. `sketch`: a write and an erase keep the bracket, `s` goes up.
* By hand: without `s` in the reading, `M = L₀ + G'`, the noise counts up to `1 + s / λ` times, `λ` the least of `L₀`. With it, once. So `s` belongs in it.

*2. Its cost*
* `forgets`: three weights, one key, only the first weight counts. Told `g` on it and `n` on each of the others, EVERY `G'`, `s` that hold the bracket, for any fixed `J`, lose at least `(1 - g j / (n i))²` of `1`.
  `keeps_it`: the plain erase has `1 / (1 + g)` there, and the tail is `0`.

*3. Asks at any price* (`Priced`, `least`, `any_floor`): a cone of tellings, each with its price. `plan_exists`: the program's ask and its `k` keys for each stage. `tail_full`.

*4. Two means* (`build`, `stage_careful`, `stage_out`, `Lives`, `lived`, `beside`).

*5. Ways as asks* (`strays_priced`, `ways`): lists of acts with a square loss `(a - w)·H (a - w) / 2`, keys `c l + Z l a`, as in `LinearEpisodes`. A day of `2 |α|` ways, by the mean plus strays to both sides, tells what the strays are
priced for, whatever the mean is, and loses just that price above what living by the mean loses. So its keys can be the `Z` of `Lives`.

| | |
|---|---|
| whole sum, asks and erases by anything | exact doubt + `s tr(D M⁻¹) a·J a`, never fooled |
| the same, told much of what doesn't count | loses near all, for ever |
| two means, ways lived by the one that stands | `(1 + d) (7 V* + 2 N tail + 4 slack)` |

**What it does not say.**
* The first mean and all asks and keeps are in the program.
* The certainty held in a stage is set by the program: no answer and no way enters it. So the store that REMEMBERS is the two means, `2 d` numbers and the clock; `k` counts what the program must work with. With `k = d` the tail is gone (`tail_full`). What the ways tell above the ask goes into the mean and is not counted.
* So the rival pays for every telling, those of its ways too. If living well tells much by itself, at no price, a rival may use that, and `beside` doesn't cover it. That is what's left open for linear episodes.
* A rival sets its asks by the day. If a day is `2 |α|` ways, one that sets each way by itself may lose less on the first day; by hand that adds up to `2 |α|` first doubts, as the `6 b` of `LinearEpisodes`.
* For this write `1 + d` is needed in size (computed: up to 6 of 8, 22 of 32); read by pairs it is gone. It stands in the proof alone. It is `1` where the keys of a stage don't hang on the truth or older answers (`HonestErase`).
* A square top, known moves, a normal or any other new noise of size one (`White`), first belief of the right size. The keys of a stage are set before it: a way may not hang on the answers of its own stage.
* `forgets` is for a sketch with one number `s` along a fixed `J`. In `whole` the law of `v` on the record is a hypothesis; that the exact belief is it, whatever the asks hung on, is from the other files.
* Not how the program finds the asks or the keys.

**Not new in kind.** Looked up, abstracts only: sketched linear bandits with the regret by the spectral tail, and that it may go linear with a heavy tail (Kuzborskij, Cella, Cesa-Bianchi 2019; Wen and others, arXiv 2410.10258), which is `forgets` in kind; robust frequent
directions, where the number `s` is learned beside the sketch (Luo and others 2019); bandits in batches, where the policy stands still in a batch (Han and others, arXiv 2004.06321). From memory: target networks, self-normalised bounds (not needed here).
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace WholeSum
open PricedEpisodes (Under undo form_swap inv_under inv_form_ge)
open HonestErase

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-! ### 1. The plain sum held whole -/

section Whole
variable {D L₀ G M J : Matrix ι ι ℝ}

lemma cauchy (hM : M.PosDef) (x y : ι → ℝ) : (x ⬝ᵥ y) ^ 2 ≤ (x ⬝ᵥ M⁻¹ *ᵥ x) * (y ⬝ᵥ M *ᵥ y) := by
  have hq : ∀ t : ℝ, 0 ≤ (x ⬝ᵥ M⁻¹ *ᵥ x) * (t * t) + (-(2 * (x ⬝ᵥ y))) * t + y ⬝ᵥ M *ᵥ y := fun t => by
    have h := form_nn hM.posSemidef (y - t • (M⁻¹ *ᵥ x))
    have h1 : M *ᵥ (M⁻¹ *ᵥ x) = x := (undo hM x).1
    have h2 : (M⁻¹ *ᵥ x) ⬝ᵥ M *ᵥ y = x ⬝ᵥ y := by rw [form_swap hM.1, h1, dotProduct_comm]
    rw [mulVec_sub, mulVec_smul, h1, sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, smul_dotProduct, dotProduct_smul, dotProduct_smul, h2, dotProduct_comm y x, dotProduct_comm (M⁻¹ *ᵥ x) x] at h
    simp only [smul_eq_mul] at h; linarith
  have := discrim_le_zero hq
  rw [discrim] at this; nlinarith

/-- What an offset costs, by its size in `M`. -/
lemma cost_in (hD : D.PosSemidef) (hM : M.PosDef) (y : ι → ℝ) : y ⬝ᵥ D *ᵥ y ≤ (D * M⁻¹).trace * (y ⬝ᵥ M *ᵥ y) := by
  obtain ⟨R, rfl⟩ := HeldPrice.root hD
  rw [tr_rows, sum_mul, HeldPrice.form_root, dotProduct]
  refine sum_le_sum fun i _ => ?_
  rw [← sq]; exact cauchy hM (R i) y

/-- **The mean read anew from the whole sum**, through any `M ≥ L₀ + G`: its only fault against the exact mean `a` is a bias, with no chance in it: `M⁻¹ B a`, `B = M - (L₀ + G)` what the store holds too much. -/
lemma bias (hM : M.PosDef) {a b : ι → ℝ} (ha : (L₀ + G) *ᵥ a = b) : a - M⁻¹ *ᵥ b = M⁻¹ *ᵥ ((M - (L₀ + G)) *ᵥ a) := by
  rw [sub_mulVec, ha, mulVec_sub, (undo hM a).2]

/-- The bias is at most `a ⬝ B a` by the size `M`. -/
lemma bias_le (hM : M.PosDef) (h : (L₀ + G).PosSemidef) (hB : (M - (L₀ + G)).PosSemidef) {a b : ι → ℝ} (ha : (L₀ + G) *ᵥ a = b) :
    (a - M⁻¹ *ᵥ b) ⬝ᵥ M *ᵥ (a - M⁻¹ *ᵥ b) ≤ a ⬝ᵥ (M - (L₀ + G)) *ᵥ a := by
  rw [bias hM ha, (undo hM _).1]
  set B := M - (L₀ + G) with hBd
  set y := M⁻¹ *ᵥ (B *ᵥ a) with hy
  have e : M *ᵥ y = B *ᵥ a := (undo hM _).1
  have h1 : y ⬝ᵥ M *ᵥ y = y ⬝ᵥ B *ᵥ a := by rw [e]
  have h2 : y ⬝ᵥ B *ᵥ y ≤ y ⬝ᵥ M *ᵥ y := by
    have : y ⬝ᵥ M *ᵥ y = y ⬝ᵥ (B + (L₀ + G)) *ᵥ y := by rw [hBd, sub_add_cancel]
    rw [this, add_mulVec, dotProduct_add]; linarith [form_nn h y]
  have h3 := form_nn hB (y - a)
  rw [mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub, form_swap hB.1 a y] at h3
  rw [← h1] at *; linarith

/-- On a record: what living by `m` loses is what is unknown at best and what `m` is off the record's mean. -/
lemma by_record {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {v : Ω → ι → ℝ} {a : ι → ℝ} {C : Matrix ι ι ℝ} (hD : D.PosSemidef) (h : Careful P (fun ω => v ω - a) C) (mean : ∀ y : ι → ℝ, ∫ ω, y ⬝ᵥ (v ω - a) ∂P = 0) (m : ι → ℝ) :
    ∫ ω, (v ω - m) ⬝ᵥ D *ᵥ (v ω - m) ∂P ≤ (D * C).trace + (a - m) ⬝ᵥ D *ᵥ (a - m) := by
  obtain ⟨i, l⟩ := loss_said hD h
  have e : ∀ ω, (v ω - m) ⬝ᵥ D *ᵥ (v ω - m) = (v ω - a) ⬝ᵥ D *ᵥ (v ω - a) + (2 * ((D *ᵥ (a - m)) ⬝ᵥ (v ω - a)) + (a - m) ⬝ᵥ D *ᵥ (a - m)) := fun ω => by
    have : v ω - m = (v ω - a) + (a - m) := by abel
    rw [this, mulVec_add, add_dotProduct, dotProduct_add, dotProduct_add, form_swap hD.1 (a - m) (v ω - a), dotProduct_comm (D *ᵥ (a - m))]; ring
  have j := ((lp h.1 (D *ᵥ (a - m))).integrable one_le_two).const_mul 2
  simp only [e]
  rw [integral_add i (show Integrable (fun ω => 2 * ((D *ᵥ (a - m)) ⬝ᵥ (v ω - a)) + (a - m) ⬝ᵥ D *ᵥ (a - m)) P from j.add (integrable_const _)), integral_add j (integrable_const _), integral_const_mul, mean]
  simpa using l

/-- **It can't be fooled.** On every record, whatever asks and erases hung on: with `G ≤ G' + s J` held, `M = L₀ + G' + s J`, the loss is at most the EXACT filter's doubt and `tr D M⁻¹ * s * (a ⬝ J a)`, `a` the exact mean. The noise costs no factor at all. `P` is the law of `v` given the record. -/
theorem whole {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {v : Ω → ι → ℝ} {a b : ι → ℝ} {G' : Matrix ι ι ℝ} {s : ℝ} (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hG : G.PosSemidef) (hG' : G'.PosSemidef) (hJ : J.PosSemidef) (hs : 0 ≤ s)
    (lo : Under G' G) (hi : Under G (G' + s • J)) (ha : (L₀ + G) *ᵥ a = b) (h : Careful P (fun ω => v ω - a) (L₀ + G)⁻¹) (mean : ∀ y : ι → ℝ, ∫ ω, y ⬝ᵥ (v ω - a) ∂P = 0) :
    ∫ ω, (v ω - (L₀ + G' + s • J)⁻¹ *ᵥ b) ⬝ᵥ D *ᵥ (v ω - (L₀ + G' + s • J)⁻¹ *ᵥ b) ∂P ≤ lies D L₀ G + (D * (L₀ + G' + s • J)⁻¹).trace * (s * (a ⬝ᵥ J *ᵥ a)) := by
  have hM : (L₀ + G' + s • J).PosDef := (h₀.add_posSemidef hG').add_posSemidef (hJ.smul hs)
  have hB : (L₀ + G' + s • J - (L₀ + G)).PosSemidef := by
    rw [show L₀ + G' + s • J - (L₀ + G) = G' + s • J - G by abel]
    exact semi_of hG.1 (hG'.add (hJ.smul hs)).1 hi
  refine (by_record hD h mean _).trans (add_le_add le_rfl ?_)
  refine (cost_in hD hM _).trans (mul_le_mul_of_nonneg_left ((bias_le hM (h₀.add_posSemidef hG).posSemidef hB ha).trans ?_) (tr_nn hD hM.inv.posSemidef))
  rw [show L₀ + G' + s • J - (L₀ + G) = G' - G + s • J by abel, add_mulVec, dotProduct_add, sub_mulVec, dotProduct_sub, smul_mulVec, dotProduct_smul, smul_eq_mul]
  linarith [lo a]

/-- So it is never worse than a multiple of knowing nothing, however large `s`: for `J = 1`, `s * tr D M⁻¹ ≤ tr D`. -/
lemma whole_safe {G' : Matrix ι ι ℝ} {s : ℝ} (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hG' : G'.PosSemidef) (hs : 0 < s) : (D * (L₀ + G' + s • 1)⁻¹).trace * s ≤ D.trace := by
  have hs1 : (s • (1 : Matrix ι ι ℝ)).PosDef := PosDef.one.smul hs
  have u := inv_under hs1 ((h₀.add_posSemidef hG').add_posSemidef hs1.posSemidef) fun y => by
    rw [add_mulVec, dotProduct_add]; linarith [form_nn (h₀.add_posSemidef hG').posSemidef y]
  have e : (s • (1 : Matrix ι ι ℝ))⁻¹ = s⁻¹ • 1 := inv_eq_right_inv (by rw [smul_mul_smul_comm, mul_inv_cancel₀ hs.ne', one_smul, Matrix.one_mul])
  have := tr_mono hD u
  rw [e, Matrix.mul_smul, Matrix.mul_one, trace_smul, smul_eq_mul] at this
  calc _ ≤ s⁻¹ * D.trace * s := by gcongr
    _ = _ := by field_simp

/-- A write and an erase keep the bracket: `s` goes up by what the erase takes off, and never comes down. -/
lemma sketch {G' G'' T : Matrix ι ι ℝ} {s δ : ℝ} (lo : Under G' G) (hi : Under G (G' + s • J)) (lo' : Under G'' (G' + T)) (hi' : Under (G' + T) (G'' + δ • J)) : Under G'' (G + T) ∧ Under (G + T) (G'' + (s + δ) • J) := by
  constructor <;> intro y <;> have h1 := lo y <;> have h2 := hi y <;> have h3 := lo' y <;> have h4 := hi' y <;>
    simp only [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul] at * <;> linarith
end Whole

/-! ### 2. What it costs: read through its upper bracket it forgets what matters -/

section Forgets
variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

lemma one_key {G' : Matrix (Fin 3) (Fin 3) ℝ} (h : G'.PosSemidef) (hr : G'.rank ≤ 1) : ∃ x : Fin 3 → ℝ, x 0 = 0 ∧ 0 < x ⬝ᵥ x ∧ x ⬝ᵥ G' *ᵥ x = 0 := by
  obtain ⟨U, rfl⟩ := keys h hr
  have f : ∀ x, x ⬝ᵥ (U * Uᵀ) *ᵥ x = (∑ i, U i 0 * x i) ^ 2 := fun x => by
    rw [← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]; simp [dotProduct, mulVec, sq]
  by_cases hu : U 1 0 = 0
  · exact ⟨![0, 1, 0], rfl, by simp [dotProduct, Fin.sum_univ_three], by rw [f]; simp [Fin.sum_univ_three, hu]⟩
  · refine ⟨![0, -U 2 0, U 1 0], rfl, ?_, by rw [f]; simp [Fin.sum_univ_three]; ring⟩
    have : 0 < U 1 0 ^ 2 := by positivity
    simp [dotProduct, Fin.sum_univ_three]; nlinarith [sq_nonneg (U 2 0)]

/-- **Read through its upper bracket the whole sum forgets what matters.** Three weights, one key. Only the first weight counts. It was told `g`, once; the ways lived tell `n` on each of the other two. ANY one key `G'` and `s` that hold the bracket `G ≤ G' + s J`, for any fixed measure `J` (between `i` and `j`), leave the first weight as good as unknown for ever: the loss is at least `(1 - g j / (n i))²`, of `1` at the start. -/
theorem forgets {g n i j s : ℝ} (hg : 0 ≤ g) (hn : 0 < n) (hi : 0 < i) (_hj : 0 < j) (hs : 0 ≤ s) (big : g * j ≤ n * i) {G' J : Matrix (Fin 3) (Fin 3) ℝ} (hG' : G'.PosSemidef) (hr : G'.rank ≤ 1) (hJ : J.PosSemidef) (Jlo : Under (i • 1) J) (Jhi : Under J (j • 1))
    (hold : Under (diagonal ![g, n, n]) (G' + s • J)) {v W : Ω → Fin 3 → ℝ} (hv : ∀ l, MemLp (fun ω => v ω l) 2 P) (hW : ∀ l, MemLp (fun ω => W ω l) 2 P)
    (one : ∀ l, ∫ ω, v ω 0 * v ω l ∂P = if l = 0 then 1 else 0) (new : ∀ l, ∫ ω, v ω 0 * W ω l ∂P = 0) :
    (1 - g * j / (n * i)) ^ 2 ≤ ∫ ω, (v ω 0 - ((1 + G' + s • J)⁻¹ *ᵥ (diagonal ![g, n, n] *ᵥ v ω + W ω)) 0) ^ 2 ∂P := by
  obtain ⟨x, x0, xx, xG⟩ := one_key hG' hr
  have hs' : n ≤ s * j := by
    have h1 := hold x
    have h2 := Jhi x
    rw [add_mulVec, dotProduct_add, xG, smul_mulVec, dotProduct_smul, smul_eq_mul] at h1
    rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul] at h2
    have e : x ⬝ᵥ diagonal ![g, n, n] *ᵥ x = n * (x ⬝ᵥ x) := by simp [dotProduct, mulVec_diagonal, Fin.sum_univ_three, x0]; ring
    rw [e] at h1
    nlinarith [mul_le_mul_of_nonneg_left h2 hs]
  have s0 : 0 < s := by by_contra h; have : s = 0 := le_antisymm (not_lt.1 h) hs
                        rw [this] at hs'; linarith
  have hM : (1 + G' + s • J).PosDef := (PosDef.one.add_posSemidef hG').add_posSemidef (hJ.smul hs)
  set M := 1 + G' + s • J with hMd
  have si : 0 < s * i := by positivity
  have hS : ((s * i) • (1 : Matrix (Fin 3) (Fin 3) ℝ)).PosDef := PosDef.one.smul si
  have u := inv_under hS hM (fun y => by
    have h1 := Jlo y
    have h2 := form_nn hG' y
    have h3 : 0 ≤ y ⬝ᵥ y := sum_nonneg fun i _ => mul_self_nonneg _
    rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul] at h1
    rw [hMd, add_mulVec, add_mulVec, one_mulVec, dotProduct_add, dotProduct_add, smul_mulVec, smul_mulVec, one_mulVec, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    nlinarith [mul_le_mul_of_nonneg_left h1 hs]) (Pi.single 0 1)
  have e : ((s * i) • (1 : Matrix (Fin 3) (Fin 3) ℝ))⁻¹ = (s * i)⁻¹ • 1 := inv_eq_right_inv (by rw [smul_mul_smul_comm, mul_inv_cancel₀ si.ne', one_smul, Matrix.one_mul])
  have u1 : M⁻¹ 0 0 ≤ (s * i)⁻¹ := by rw [e] at u; simpa using u
  have u0 : 0 ≤ M⁻¹ 0 0 := by have := form_nn hM.inv.posSemidef (Pi.single 0 1); simpa using this
  have c1 : M⁻¹ 0 0 * g ≤ g * j / (n * i) := by
    calc _ ≤ (s * i)⁻¹ * g := by gcongr
      _ ≤ _ := by rw [inv_mul_eq_div, div_le_div_iff₀ si (by positivity)]; nlinarith [mul_nonneg hg hi.le]
  have c2 : g * j / (n * i) ≤ 1 := (div_le_one (by positivity)).2 big
  let X : Ω → ℝ := fun ω => v ω 0 - (M⁻¹ *ᵥ (diagonal ![g, n, n] *ᵥ v ω + W ω)) 0
  have eX : ∀ ω, X ω = v ω 0 - ∑ l, (M⁻¹ 0 l * ![g, n, n] l * v ω l + M⁻¹ 0 l * W ω l) := fun ω => by
    simp only [X, mulVec, dotProduct, Pi.add_apply]; congr 1
    refine sum_congr rfl fun l _ => ?_
    have := mulVec_diagonal ![g, n, n] (v ω) l
    simp only [mulVec, dotProduct] at this; rw [this]; ring
  have lX : MemLp X 2 P := by
    have := (hv 0).sub (memLp_finsetSum univ fun l _ => ((hv l).const_mul (M⁻¹ 0 l * ![g, n, n] l)).add ((hW l).const_mul (M⁻¹ 0 l)))
    refine this.ae_eq (.of_forall fun ω => ?_)
    simp only [Pi.sub_apply, Pi.add_apply, eX]
  have hc : ∫ ω, v ω 0 * X ω ∂P = 1 - M⁻¹ 0 0 * g := by
    have i1 : ∀ l, Integrable (fun ω => v ω 0 * v ω l) P := fun l => (hv 0).integrable_mul (hv l)
    have i2 : ∀ l, Integrable (fun ω => v ω 0 * W ω l) P := fun l => (hv 0).integrable_mul (hW l)
    have e2 : ∀ ω, v ω 0 * X ω = v ω 0 * v ω 0 - ∑ l, (M⁻¹ 0 l * ![g, n, n] l * (v ω 0 * v ω l) + M⁻¹ 0 l * (v ω 0 * W ω l)) := fun ω => by
      rw [eX, mul_sub, mul_sum]; congr 1; exact sum_congr rfl fun l _ => by ring
    have i3 : ∀ l ∈ (univ : Finset (Fin 3)), Integrable (fun ω => M⁻¹ 0 l * ![g, n, n] l * (v ω 0 * v ω l) + M⁻¹ 0 l * (v ω 0 * W ω l)) P := fun l _ => ((i1 l).const_mul _).add ((i2 l).const_mul _)
    simp only [e2]
    rw [integral_sub (i1 0) (integrable_finsetSum _ i3), integral_finsetSum _ i3, one 0]
    have : ∀ l, ∫ ω, (M⁻¹ 0 l * ![g, n, n] l * (v ω 0 * v ω l) + M⁻¹ 0 l * (v ω 0 * W ω l)) ∂P = M⁻¹ 0 l * ![g, n, n] l * if l = 0 then 1 else 0 := fun l => by
      rw [integral_add ((i1 l).const_mul _) ((i2 l).const_mul _), integral_const_mul, integral_const_mul, one, new]; ring
    simp only [this]; simp
  have h0 : ∫ ω, v ω 0 ^ 2 ∂P = 1 := by have := one 0; simpa [sq] using this
  set t := ∫ ω, v ω 0 * X ω ∂P
  have p : 0 ≤ ∫ ω, (X ω - t * v ω 0) ^ 2 ∂P := integral_nonneg fun _ => sq_nonneg _
  have e3 : ∫ ω, (X ω - t * v ω 0) ^ 2 ∂P = ∫ ω, X ω ^ 2 ∂P - t ^ 2 := by
    have e4 : ∀ ω, (X ω - t * v ω 0) ^ 2 = X ω ^ 2 - (2 * t * (v ω 0 * X ω) - t ^ 2 * v ω 0 ^ 2) := fun ω => by ring
    have i5 : Integrable (fun ω => v ω 0 * X ω) P := (hv 0).integrable_mul lX
    simp only [e4]
    rw [integral_sub lX.integrable_sq (show Integrable (fun ω => 2 * t * (v ω 0 * X ω) - t ^ 2 * v ω 0 ^ 2) P from (i5.const_mul _).sub ((hv 0).integrable_sq.const_mul _)), integral_sub (i5.const_mul _) ((hv 0).integrable_sq.const_mul _), integral_const_mul, integral_const_mul, h0]
    change _ - (2 * t * t - _) = _; ring
  calc (1 - g * j / (n * i)) ^ 2 ≤ t ^ 2 := by rw [hc]; gcongr
    _ ≤ ∫ ω, X ω ^ 2 ∂P := by linarith

/-- The plain erase just keeps that one key: its doubt there is `1 / (1 + g)`, and the tail is `0`. -/
lemma keeps_it {g n : ℝ} (hg : 0 ≤ g) (hn : 0 ≤ n) : (diagonal ![g, 0, 0]).rank ≤ 1 ∧ Under (diagonal ![g, 0, 0]) (diagonal ![g, n, n]) ∧ lies (diagonal ![1, 0, 0]) 1 (diagonal ![g, 0, 0]) = 1 / (1 + g) ∧ tail 1 (diagonal ![1, 0, 0]) (1 : Matrix (Fin 3) (Fin 3) ℝ) = 0 := by
  have rk : ∀ a : ℝ, (diagonal ![a, 0, 0]).rank ≤ 1 := fun a => by
    have : diagonal ![a, 0, 0] = vecMulVec ![a, 0, 0] ![1, 0, 0] := by
      ext p q; fin_cases p <;> fin_cases q <;> simp [vecMulVec_apply]
    rw [this]; exact rank_vecMulVec_le _ _
  have hD : (diagonal ![(1 : ℝ), 0, 0]).PosSemidef := .diagonal fun l => by fin_cases l <;> simp
  refine ⟨rk g, fun y => ?_, ?_, ?_⟩
  · simp only [dotProduct, mulVec_diagonal, Fin.sum_univ_three]
    simp; nlinarith [mul_nonneg hn (sq_nonneg (y 1)), mul_nonneg hn (sq_nonneg (y 2))]
  · have : (1 + diagonal ![g, 0, 0])⁻¹ = diagonal ![1 / (1 + g), 1, 1] := by
      refine inv_eq_right_inv ?_
      have : 1 + g ≠ 0 := by positivity
      ext p q; fin_cases p <;> fin_cases q <;> simp [this]
    rw [lies, this, diagonal_mul_diagonal, trace_diagonal]; simp [Fin.sum_univ_three]
  · refine le_antisymm ?_ (tail_nn hD .one)
    refine (tail_le hD .one (rk 1)).trans (le_of_eq ?_)
    have : (1 : Matrix (Fin 3) (Fin 3) ℝ) - diagonal ![1, 0, 0] = diagonal ![0, 1, 1] := by
      ext p q; fin_cases p <;> fin_cases q <;> simp
    rw [misses, this, Matrix.mul_one, diagonal_transpose, diagonal_mul_diagonal, diagonal_mul_diagonal, trace_diagonal]; simp [Fin.sum_univ_three]
end Forgets

/-! ### 3. Asks at a price of any kind -/

section Cone
variable {D L₀ : Matrix ι ι ℝ} {𝒞 : Set (Matrix ι ι ℝ × ℝ)} {k : ℕ}

/-- What can be asked, each telling with its price: scaled and added at will. -/
structure Priced (𝒞 : Set (Matrix ι ι ℝ × ℝ)) : Prop where
  semi : ∀ p ∈ 𝒞, p.1.PosSemidef
  nn : ∀ p ∈ 𝒞, 0 ≤ p.2
  zero : (0 : Matrix ι ι ℝ × ℝ) ∈ 𝒞
  add : ∀ p ∈ 𝒞, ∀ q ∈ 𝒞, p + q ∈ 𝒞
  smul : ∀ p ∈ 𝒞, ∀ c : ℝ, 0 ≤ c → c • p ∈ 𝒞

/-- The best single ask for `M` days. -/
noncomputable def least (D L₀ : Matrix ι ι ℝ) (𝒞 : Set (Matrix ι ι ℝ × ℝ)) (M : ℝ) : ℝ := ⨅ p : 𝒞, (p.1.2 + M * lies D L₀ p.1.1)

lemma least_bdd (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) {M : ℝ} (hM : 0 ≤ M) : BddBelow (Set.range fun p : 𝒞 => p.1.2 + M * lies D L₀ p.1.1) :=
  ⟨0, by rintro _ ⟨p, rfl⟩; exact add_nonneg (hK.nn _ p.2) (mul_nonneg hM (lies_nn hD h₀ (hK.semi _ p.2)))⟩

lemma least_le (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) {M : ℝ} (hM : 0 ≤ M) {p : Matrix ι ι ℝ × ℝ} (hp : p ∈ 𝒞) : least D L₀ 𝒞 M ≤ p.2 + M * lies D L₀ p.1 :=
  ciInf_le (least_bdd hK hD h₀ hM) ⟨p, hp⟩

lemma least_nn (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) {M : ℝ} (hM : 0 ≤ M) : 0 ≤ least D L₀ 𝒞 M :=
  Real.iInf_nonneg fun p => add_nonneg (hK.nn _ p.2) (mul_nonneg hM (lies_nn hD h₀ (hK.semi _ p.2)))

lemma least_mono (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) {M N : ℝ} (hM : 0 ≤ M) (h : M ≤ N) : least D L₀ 𝒞 M ≤ least D L₀ 𝒞 N := by
  have : Nonempty 𝒞 := ⟨⟨0, hK.zero⟩⟩
  exact le_ciInf fun p => (least_le hK hD h₀ hM p.2).trans (add_le_add le_rfl (mul_le_mul_of_nonneg_right h (lies_nn hD h₀ (hK.semi _ p.2))))

lemma least_root (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) {M N : ℝ} (hM : 0 < M) (hMN : M ≤ N) : least D L₀ 𝒞 M ≤ √(M / N) * least D L₀ 𝒞 N := by
  have hN := hM.trans_le hMN
  set l := √(M / N) with hl
  have l0 : 0 < l := Real.sqrt_pos.2 (div_pos hM hN)
  have l1 : l ≤ 1 := Real.sqrt_le_one.2 ((div_le_one hN).2 hMN)
  have l2 : l * l * N = M := by rw [Real.mul_self_sqrt (div_pos hM hN).le]; field_simp
  have : Nonempty 𝒞 := ⟨⟨0, hK.zero⟩⟩
  rw [least, least, Real.mul_iInf_of_nonneg l0.le]
  refine le_ciInf fun p => ?_
  have hT := hK.semi _ p.2
  refine (least_le hK hD h₀ hM.le (hK.smul _ p.2 l l0.le)).trans ?_
  have h1 : lies D L₀ (l • p.1.1) ≤ l⁻¹ * lies D L₀ p.1.1 := by
    have pd := (h₀.add_posSemidef hT).smul l0
    have u := tr_mono hD (inv_under pd (h₀.add_posSemidef (hT.smul l0.le)) fun y => by
      simp only [smul_mulVec, add_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
      nlinarith [form_nn h₀.posSemidef y])
    have e : (l • (L₀ + p.1.1))⁻¹ = l⁻¹ • (L₀ + p.1.1)⁻¹ := by
      refine inv_eq_right_inv ?_
      rw [smul_mul_smul_comm, mul_inv_cancel₀ l0.ne', one_smul, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 (h₀.add_posSemidef hT).isUnit)]
    rwa [e, Matrix.mul_smul, trace_smul, smul_eq_mul] at u
  have : M * lies D L₀ (l • p.1.1) ≤ l * (N * lies D L₀ p.1.1) := by
    calc _ ≤ M * (l⁻¹ * lies D L₀ p.1.1) := by gcongr
      _ = _ := by rw [← l2]; field_simp
  simp only [Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  linarith

/-- What any agent pays that holds its whole record, on each record, its asks by any answers. -/
theorem any_floor (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) {r : ℕ → Matrix ι ι ℝ × ℝ} (hr : ∀ n, r n ∈ 𝒞) (N : ℕ) :
    least D L₀ 𝒞 N ≤ ∑ n ∈ range N, ((r n).2 + lies D L₀ (∑ i ∈ range n, (r i).1)) ∧ (0 < N → lies D L₀ 0 ≤ ∑ n ∈ range N, ((r n).2 + lies D L₀ (∑ i ∈ range n, (r i).1))) := by
  have mem : ∀ n, ∑ i ∈ range n, r i ∈ 𝒞 := fun n => by
    induction n with
    | zero => simpa using hK.zero
    | succ n ih => rw [sum_range_succ]; exact hK.add _ ih _ (hr n)
  have f1 : ∀ n, (∑ i ∈ range n, r i).1 = ∑ i ∈ range n, (r i).1 := fun n => Prod.fst_sum
  have f2 : ∀ n, (∑ i ∈ range n, r i).2 = ∑ i ∈ range n, (r i).2 := fun n => Prod.snd_sum
  have sm : ∀ n, (∑ i ∈ range n, (r i).1).PosSemidef := fun n => by rw [← f1]; exact hK.semi _ (mem n)
  have l0 := fun n => lies_nn hD h₀ (sm n)
  constructor
  · refine (least_le hK hD h₀ (Nat.cast_nonneg N) (mem N)).trans ?_
    rw [sum_add_distrib, f1, f2]
    refine add_le_add le_rfl ?_
    calc (N : ℝ) * lies D L₀ (∑ i ∈ range N, (r i).1) = ∑ n ∈ range N, lies D L₀ (∑ i ∈ range N, (r i).1) := by simp
      _ ≤ _ := sum_le_sum fun n hn => lies_anti hD h₀ (sm n) (sm N) (under_of ?_)
    rw [← sum_range_add_sum_Ico _ (mem_range.1 hn).le, add_sub_cancel_left]
    exact posSemidef_sum _ fun i _ => hK.semi _ (hr i)
  · intro hN
    refine le_trans ?_ (single_le_sum (fun n _ => add_nonneg (hK.nn _ (hr n)) (l0 n)) (mem_range.2 hN))
    simpa using hK.nn _ (hr 0)

/-- With room for every direction there is no tail. -/
lemma tail_full (hD : D.PosSemidef) {C : Matrix ι ι ℝ} (hC : C.PosSemidef) (hk : Fintype.card ι ≤ k) : tail k D C = 0 :=
  le_antisymm ((tail_le hD hC (L := 1) ((rank_le_card_width _).trans hk)).trans (by simp [misses])) (tail_nn hD hC)

/-- **What the program sets for each stage**, `2 ^ e` days long: an ask near the best for so many days, and the `k` keys to keep of it. No answer enters. -/
structure Plan (k : ℕ) (D L₀ : Matrix ι ι ℝ) (𝒞 : Set (Matrix ι ι ℝ × ℝ)) (η : ℕ → ℝ) (ask : ℕ → Matrix ι ι ℝ × ℝ) (keep : ℕ → Matrix ι ι ℝ) : Prop where
  ask_mem : ∀ e, ask e ∈ 𝒞
  near : ∀ e, (ask e).2 + 2 ^ e * lies D L₀ (ask e).1 ≤ least D L₀ 𝒞 (2 ^ e) + η e
  semi : ∀ e, (keep e).PosSemidef
  small : ∀ e, (keep e).rank ≤ k
  less : ∀ e, Under (keep e) (ask e).1
  close : ∀ e, 2 ^ e * lies D L₀ (keep e) ≤ 2 ^ e * lies D L₀ (ask e).1 + 2 ^ e * tail k D L₀⁻¹ + η e

theorem plan_exists (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (k : ℕ) {η : ℕ → ℝ} (hη : ∀ e, 0 < η e) : ∃ ask keep, Plan k D L₀ 𝒞 η ask keep := by
  have : Nonempty 𝒞 := ⟨⟨0, hK.zero⟩⟩
  have H : ∀ e : ℕ, ∃ p : Matrix ι ι ℝ × ℝ, ∃ G : Matrix ι ι ℝ, p ∈ 𝒞 ∧ p.2 + 2 ^ e * lies D L₀ p.1 ≤ least D L₀ 𝒞 (2 ^ e) + η e ∧ G.PosSemidef ∧ G.rank ≤ k ∧ Under G p.1 ∧ 2 ^ e * lies D L₀ G ≤ 2 ^ e * lies D L₀ p.1 + 2 ^ e * tail k D L₀⁻¹ + η e := fun e => by
    have e0 : (0 : ℝ) < 2 ^ e := by positivity
    obtain ⟨p, hp⟩ := exists_lt_of_ciInf_lt (show least D L₀ 𝒞 (2 ^ e) < least D L₀ 𝒞 (2 ^ e) + η e by linarith [hη e])
    obtain ⟨L, hL⟩ := exists_lt_of_ciInf_lt (show tail k D L₀⁻¹ < tail k D L₀⁻¹ + η e / 2 ^ e by linarith [div_pos (hη e) e0])
    obtain ⟨G, a, b, c, d⟩ := erase_tail hD h₀ (hK.semi _ p.2) L.2
    refine ⟨p, G, p.2, hp.le, a, c, b, ?_⟩
    have := mul_le_mul_of_nonneg_left (d.trans (add_le_add le_rfl hL.le)) e0.le
    rw [mul_add, mul_add, mul_div_cancel₀ _ e0.ne'] at this; linarith
  choose p G h1 h2 h3 h4 h5 h6 using H
  exact ⟨p, G, h1, h2, h3, h4, h5, h6⟩

/-- The sum over the stages goes by the last one: `√2` a stage. -/
lemma stages_sum (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (m : ℕ) : ∑ e ∈ range m, least D L₀ 𝒞 (2 ^ e) ≤ 5 / 2 * least D L₀ 𝒞 (2 ^ m) := by
  induction m with
  | zero => simpa using least_nn hK hD h₀ zero_le_one
  | succ m ih =>
    have h := least_root hK hD h₀ (M := 2 ^ m) (N := 2 ^ (m + 1)) (by positivity) (by gcongr <;> simp)
    have e : (2 : ℝ) ^ m / 2 ^ (m + 1) = 1 / 2 := by rw [pow_succ]; field_simp
    have r : √((2 : ℝ) ^ m / 2 ^ (m + 1)) ≤ 5 / 7 := by rw [e]; exact Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
    have n := least_nn hK hD h₀ (M := 2 ^ (m + 1)) (by positivity)
    have := h.trans (mul_le_mul_of_nonneg_right r n)
    rw [sum_range_succ]; linarith
end Cone

/-! ### 4. Live by one mean, write another -/

section Stage
variable {ρ : Type*} [Fintype ρ] [DecidableEq ρ] {D L₀ : Matrix ι ι ℝ}

/-- The mean that is written, from the first one on, by the filter with what is held, `G`. `p`: the truth, and the keys met day by day (`ρ` of them, over the size of the noise); `x`: the noise. -/
noncomputable def build (L₀ : Matrix ι ι ℝ) (G : ℕ → Matrix ι ι ℝ) (m₀ : ι → ℝ) (p : (ι → ℝ) × (ℕ → ρ → ι → ℝ)) (x : ℕ → ρ → ℝ) : ℕ → ι → ℝ
  | 0 => m₀
  | n + 1 => build L₀ G m₀ p x n + (L₀ + G n + (of (p.2 n))ᵀ * of (p.2 n))⁻¹ *ᵥ ((of (p.2 n))ᵀ *ᵥ (of (p.2 n) *ᵥ (p.1 - build L₀ G m₀ p x n) + x n))

/-- New noise, of size one, none of it hanging together with other noise. -/
structure White (R : Measure (ℕ → ρ → ℝ)) : Prop where
  size : ∀ n, Careful R (fun x => x n) (1 : Matrix ρ ρ ℝ)
  mean : ∀ n (y : ρ → ℝ), ∫ x, y ⬝ᵥ x n ∂R = 0
  new : ∀ n j, n < j → ∀ y z : ρ → ℝ, ∫ x, (y ⬝ᵥ x n) * (z ⬝ᵥ x j) ∂R = 0

lemma gram_psd (Z : Matrix ρ ι ℝ) : (Zᵀ * Z).PosSemidef := by simpa using posSemidef_conjTranspose_mul_self Z

/-- **For ANY truth and any keys that were set before the noise fell**, however well they were picked to do harm, the written mean is careful for `q` times what is held, `q` the size of the first error by `L₀`, or `1`. -/
theorem stage_careful {R : Measure (ℕ → ρ → ℝ)} [IsProbabilityMeasure R] (hR : White R) (h₀ : L₀.PosDef) {G : ℕ → Matrix ι ι ℝ} (g0 : G 0 = 0) (hG : ∀ n, (G n).PosSemidef) {m₀ : ι → ℝ} {p : (ι → ℝ) × (ℕ → ρ → ι → ℝ)}
    (less : ∀ n, Under (G (n + 1)) (G n + (of (p.2 n))ᵀ * of (p.2 n))) {q : ℝ} (q1 : 1 ≤ q) (hq : (p.1 - m₀) ⬝ᵥ L₀ *ᵥ (p.1 - m₀) ≤ q) (n : ℕ) :
    Careful R (fun x => p.1 - build L₀ G m₀ p x n) (q • (L₀ + G n)⁻¹) := by
  have q0 : 0 < q := by linarith
  have qi : 0 < q⁻¹ := inv_pos.2 q0
  have inv : ∀ {A : Matrix ι ι ℝ}, A.PosDef → (q⁻¹ • A)⁻¹ = q • A⁻¹ := fun {A} hA => by
    refine inv_eq_right_inv ?_
    rw [smul_mul_smul_comm, inv_mul_cancel₀ q0.ne', one_smul, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 hA.isUnit)]
  let Z : ℕ → Matrix ρ ι ℝ := fun n => of (p.2 n)
  have nu : ∀ (y : ι → ℝ) n (x : ℕ → ρ → ℝ), y ⬝ᵥ (q⁻¹ • ((Z n)ᵀ *ᵥ x n)) = (q⁻¹ • (Z n *ᵥ y)) ⬝ᵥ x n := fun y n x => by
    rw [dotProduct_smul, smul_dotProduct, dotProduct_mulVec, vecMul_transpose]
  have key := careful_life (P := R) (L₀ := q⁻¹ • L₀) (v := fun _ => p.1) (m := fun n x => build L₀ G m₀ p x n) (ν := fun n x => q⁻¹ • ((Z n)ᵀ *ᵥ x n)) (G := fun n => q⁻¹ • G n) (T := fun n => q⁻¹ • ((Z n)ᵀ * Z n))
    (h₀.smul qi) (fun n => (hG n).smul qi.le) (fun n => (gram_psd _).smul qi.le) (fun n y => by
      have := less n y
      simp only [smul_mulVec, add_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul] at this ⊢
      rw [← mul_add]; exact mul_le_mul_of_nonneg_left this qi.le)
    ⟨fun i => memLp_const _, fun y => by
      simp only [build, integral_const, probReal_univ, one_smul]
      rw [g0, smul_zero, add_zero, inv h₀, smul_mulVec, dotProduct_smul, smul_eq_mul, mul_comm]
      exact (cauchy h₀ _ _).trans (mul_le_mul_of_nonneg_left hq (form_nn h₀.inv.posSemidef y))⟩
    (fun n => ⟨fun i => by
        have := (lp (hR.size n).1 ((Z n)ᵀ i)).const_mul q⁻¹
        exact this, fun y => by
        simp only [nu]
        refine ((hR.size n).2 _).trans ?_
        rw [one_mulVec, smul_dotProduct, dotProduct_smul, smul_mulVec, dotProduct_smul, ← mulVec_mulVec, dotProduct_mulVec y, vecMul_transpose, smul_eq_mul, smul_eq_mul]
        have : 0 ≤ (Z n *ᵥ y) ⬝ᵥ (Z n *ᵥ y) := sum_nonneg fun i _ => mul_self_nonneg _
        have h2 : q⁻¹ ≤ 1 := inv_le_one_of_one_le₀ q1
        nlinarith [mul_nonneg qi.le this]⟩)
    (fun n y z => by simp only [nu, build]; rw [integral_const_mul, hR.mean, mul_zero])
    (fun n j hj y z => by simp only [nu]; exact hR.new n j hj _ _)
    (fun n x => by
      have hP : (L₀ + G n + (Z n)ᵀ * Z n).PosDef := (h₀.add_posSemidef (hG n)).add_posSemidef (gram_psd _)
      rw [← smul_add, ← smul_add, inv hP, build]
      change _ + (L₀ + G n + (Z n)ᵀ * Z n)⁻¹ *ᵥ ((Z n)ᵀ *ᵥ (Z n *ᵥ (p.1 - build L₀ G m₀ p x n) + x n)) = _
      congr 1
      have : (q⁻¹ • ((Z n)ᵀ * Z n)) *ᵥ p.1 + q⁻¹ • ((Z n)ᵀ *ᵥ x n) - (q⁻¹ • ((Z n)ᵀ * Z n)) *ᵥ build L₀ G m₀ p x n = q⁻¹ • ((Z n)ᵀ *ᵥ (Z n *ᵥ (p.1 - build L₀ G m₀ p x n) + x n)) := by
        rw [smul_mulVec, smul_mulVec, ← smul_add, ← smul_sub, mulVec_add, mulVec_sub, mulVec_sub, mulVec_mulVec, mulVec_mulVec]; congr 1; abel
      rw [this, smul_mulVec, mulVec_smul, smul_smul, mul_inv_cancel₀ q0.ne', one_smul]) n
  rwa [← smul_add, inv (h₀.add_posSemidef (hG n))] at key

lemma inv_cont {X : Type*} [TopologicalSpace X] {f : X → Matrix ι ι ℝ} (hf : Continuous f) (hp : ∀ x, (f x).PosDef) : Continuous fun x => (f x)⁻¹ := by
  simp only [Matrix.inv_def, Ring.inverse_eq_inv']
  exact (hf.matrix_det.inv₀ fun x => (hp x).det_pos.ne').smul hf.matrix_adjugate

lemma build_cont (h₀ : L₀.PosDef) {G : ℕ → Matrix ι ι ℝ} (hG : ∀ n, (G n).PosSemidef) (m₀ : ι → ℝ) (n : ℕ) : Continuous fun w : ((ι → ℝ) × (ℕ → ρ → ι → ℝ)) × (ℕ → ρ → ℝ) => build L₀ G m₀ w.1 w.2 n := by
  induction n with
  | zero => exact continuous_const
  | succ n ih =>
    have hZ : Continuous fun w : ((ι → ℝ) × (ℕ → ρ → ι → ℝ)) × (ℕ → ρ → ℝ) => (of (w.1.2 n) : Matrix ρ ι ℝ) := (continuous_apply n).comp (continuous_snd.comp continuous_fst)
    have hx : Continuous fun w : ((ι → ℝ) × (ℕ → ρ → ι → ℝ)) × (ℕ → ρ → ℝ) => w.2 n := (continuous_apply n).comp continuous_snd
    have hi := inv_cont (f := fun w : ((ι → ℝ) × (ℕ → ρ → ι → ℝ)) × (ℕ → ρ → ℝ) => L₀ + G n + (of (w.1.2 n))ᵀ * of (w.1.2 n)) (continuous_const.add (hZ.matrix_transpose.matrix_mul hZ)) fun w => (h₀.add_posSemidef (hG n)).add_posSemidef (gram_psd _)
    exact ih.add (hi.matrix_mulVec (hZ.matrix_transpose.matrix_mulVec ((hZ.matrix_mulVec ((continuous_fst.comp continuous_fst).sub ih)).add hx)))

/-- What is held on day `n` of a stage of `M` days: the kept keys, growing by an even share a day. -/
noncomputable def rising (M : ℕ) (H : Matrix ι ι ℝ) (n : ℕ) : Matrix ι ι ℝ := (((min n M : ℕ) : ℝ) / M) • H

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- **One stage, in the mean over all that went before it.** The keys `Z` of the stage may hang on the truth and on everything before (`old`): on the mean that is lived by, so on all older answers. The mean written in the stage comes out with a true loss of at most `(1 + d)` times what is held. -/
theorem stage_out {R : Measure (ℕ → ρ → ℝ)} [IsProbabilityMeasure R] (hR : White R) (hD : D.PosSemidef) (h₀ : L₀.PosDef) {H : Matrix ι ι ℝ} (hH : H.PosSemidef) {M : ℕ} (hM : 0 < M) {m₀ : ι → ℝ} {v : Ω → ι → ℝ} {Z : ℕ → Ω → ρ → ι → ℝ} {ξ : Ω → ℕ → ρ → ℝ}
    (hv : Measurable v) (hZ : ∀ n, Measurable (Z n)) (hξ : Measurable ξ) (first : Careful P (fun ω => v ω - m₀) L₀⁻¹) (law : P.map ξ = R) (old : IndepFun (fun ω => (v ω, fun n => Z n ω)) ξ P)
    (told : ∀ n ω, Under ((M : ℝ)⁻¹ • H) ((of (Z n ω))ᵀ * of (Z n ω))) :
    ∫ ω, (v ω - build L₀ (rising M H) m₀ (v ω, fun n => Z n ω) (ξ ω) M) ⬝ᵥ D *ᵥ (v ω - build L₀ (rising M H) m₀ (v ω, fun n => Z n ω) (ξ ω) M) ∂P ≤ (1 + Fintype.card ι) * lies D L₀ H := by
  have M0 : (0 : ℝ) < M := by exact_mod_cast hM
  have hG : ∀ n, (rising M H n).PosSemidef := fun n => hH.smul (by positivity)
  let p : Ω → (ι → ℝ) × (ℕ → ρ → ι → ℝ) := fun ω => (v ω, fun n => Z n ω)
  have hp : Measurable p := hv.prodMk (measurable_pi_iff.2 hZ)
  let f : ((ι → ℝ) × (ℕ → ρ → ι → ℝ)) × (ℕ → ρ → ℝ) → ℝ := fun w => (w.1.1 - build L₀ (rising M H) m₀ w.1 w.2 M) ⬝ᵥ D *ᵥ (w.1.1 - build L₀ (rising M H) m₀ w.1 w.2 M)
  have hf : Continuous f := by
    have h1 : Continuous fun w : ((ι → ℝ) × (ℕ → ρ → ι → ℝ)) × (ℕ → ρ → ℝ) => w.1.1 - build L₀ (rising M H) m₀ w.1 w.2 M := (continuous_fst.comp continuous_fst).sub (build_cont h₀ hG m₀ M)
    exact h1.dotProduct (continuous_const.matrix_mulVec h1)
  have f0 : ∀ w, 0 ≤ f w := fun w => form_nn hD _
  have hF : Measurable fun w => ENNReal.ofReal (f w) := hf.measurable.ennreal_ofReal
  have l0 := lies_nn hD h₀ hH
  let q : Ω → ℝ := fun ω => 1 + (v ω - m₀) ⬝ᵥ L₀ *ᵥ (v ω - m₀)
  have q1 : ∀ ω, 1 ≤ q ω := fun ω => le_add_of_nonneg_right (form_nn h₀.posSemidef _)
  obtain ⟨iq, lq⟩ := loss_said h₀.posSemidef first
  rw [mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 h₀.isUnit), trace_one] at lq
  have iq' : Integrable q P := (integrable_const _).add iq
  have lq' : ∫ ω, q ω ∂P ≤ 1 + Fintype.card ι := by
    simp only [q]; rw [integral_add (integrable_const _) iq]; simpa using lq
  have inner : ∀ ω, ∫⁻ x, ENNReal.ofReal (f (p ω, x)) ∂R ≤ ENNReal.ofReal (q ω * lies D L₀ H) := fun ω => by
    have c := stage_careful hR h₀ (G := rising M H) (m₀ := m₀) (p := p ω) (by simp [rising]) hG (fun n y => by
      have h1 := told n ω y
      have h2 := form_nn hH y
      have h3 := form_nn (gram_psd (of (Z n ω))) y
      simp only [rising, smul_mulVec, add_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul] at h1 ⊢
      change _ ≤ _ + y ⬝ᵥ ((of (Z n ω))ᵀ * of (Z n ω)) *ᵥ y
      rcases lt_or_ge n M with hn | hn
      · rw [min_eq_left hn.le, min_eq_left (Nat.succ_le_of_lt hn)]; push_cast; rw [add_div, one_div, add_mul]; linarith
      · rw [min_eq_right hn, min_eq_right (hn.trans n.le_succ)]; linarith) (q1 ω) (by simp only [q, p]; linarith) M
    obtain ⟨i, l⟩ := loss_said hD c
    rw [← ofReal_integral_eq_lintegral_ofReal i (.of_forall fun x => f0 (p ω, x))]
    refine ENNReal.ofReal_le_ofReal (l.trans (le_of_eq ?_))
    rw [Matrix.mul_smul, trace_smul, smul_eq_mul, lies, rising, min_self, div_self M0.ne', one_smul]
  have out : ∫⁻ ω, ENNReal.ofReal (f (p ω, ξ ω)) ∂P ≤ ENNReal.ofReal ((1 + Fintype.card ι) * lies D L₀ H) := by
    calc _ = ∫⁻ w, ENNReal.ofReal (f w) ∂((P.map p).prod R) := by
          rw [← law, ← (indepFun_iff_map_prod_eq_prod_map_map hp.aemeasurable hξ.aemeasurable).1 old, lintegral_map hF (hp.prodMk hξ)]
      _ = ∫⁻ ω, ∫⁻ x, ENNReal.ofReal (f (p ω, x)) ∂R ∂P := by rw [lintegral_prod _ hF.aemeasurable, lintegral_map hF.lintegral_prod_right' hp]
      _ ≤ ∫⁻ ω, ENNReal.ofReal (q ω * lies D L₀ H) ∂P := lintegral_mono inner
      _ = ENNReal.ofReal (∫ ω, q ω * lies D L₀ H ∂P) := (ofReal_integral_eq_lintegral_ofReal (iq'.mul_const _) (.of_forall fun ω => mul_nonneg (zero_le_one.trans (q1 ω)) l0)).symm
      _ ≤ _ := ENNReal.ofReal_le_ofReal (by rw [integral_mul_const]; gcongr)
  rw [integral_eq_lintegral_of_nonneg_ae (.of_forall fun ω => f0 (p ω, ξ ω)) (hf.measurable.comp (hp.prodMk hξ)).aestronglyMeasurable]
  exact ENNReal.toReal_le_of_le_ofReal (by positivity) out

variable {𝒞 : Set (Matrix ι ι ℝ × ℝ)} {k : ℕ} {η : ℕ → ℝ} {ask : ℕ → Matrix ι ι ℝ × ℝ} {keep : ℕ → Matrix ι ι ℝ}

/-- **An agent that lives by one mean while it writes another.** `μ e` is lived by for all of stage `e`; the written mean starts from `m₀` anew and is lived by in the next one. What it meets in a stage, `Z e`, may hang on `μ e` in any way, on the truth, on all that went before the stage; it must hold the day's share of the ask. -/
structure Lives (P : Measure Ω) (R : Measure (ℕ → ρ → ℝ)) (L₀ : Matrix ι ι ℝ) (ask : ℕ → Matrix ι ι ℝ × ℝ) (keep : ℕ → Matrix ι ι ℝ) (m₀ : ι → ℝ) (v : Ω → ι → ℝ) (μ : ℕ → Ω → ι → ℝ) (Z : ℕ → ℕ → Ω → ρ → ι → ℝ) (ξ : ℕ → Ω → ℕ → ρ → ℝ) : Prop where
  truth : Measurable v
  first : Careful P (fun ω => v ω - m₀) L₀⁻¹
  met : ∀ e n, Measurable (Z e n)
  noise : ∀ e, Measurable (ξ e)
  law : ∀ e, P.map (ξ e) = R
  old : ∀ e, IndepFun (fun ω => (v ω, fun n => Z e n ω)) (ξ e) P
  told : ∀ e n ω, Under (((2 : ℝ) ^ e)⁻¹ • (ask e).1) ((of (Z e n ω))ᵀ * of (Z e n ω))
  start : ∀ ω, μ 0 ω = m₀
  next : ∀ e ω, μ (e + 1) ω = build L₀ (rising (2 ^ e) (keep e)) m₀ (v ω, fun n => Z e n ω) (ξ e ω) (2 ^ e)

/-- **Its whole life**, after `m + 1` stages, `2 ^ (m + 1) - 1` days, so for every `N` with `2 ^ m ≤ N < 2 ^ (m + 1)`: price and true loss, in the mean. -/
theorem lived {R : Measure (ℕ → ρ → ℝ)} [IsProbabilityMeasure R] (hR : White R) (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hη : ∀ e, 0 ≤ η e) (pl : Plan k D L₀ 𝒞 η ask keep) {m₀ : ι → ℝ} {v : Ω → ι → ℝ} {μ : ℕ → Ω → ι → ℝ} {Z : ℕ → ℕ → Ω → ρ → ι → ℝ} {ξ : ℕ → Ω → ℕ → ρ → ℝ}
    (h : Lives P R L₀ ask keep m₀ v μ Z ξ) (m : ℕ) {N : ℕ} (hN : 2 ^ m ≤ N) :
    ∑ e ∈ range (m + 1), ((ask e).2 + 2 ^ e * ∫ ω, (v ω - μ e ω) ⬝ᵥ D *ᵥ (v ω - μ e ω) ∂P) ≤ (1 + Fintype.card ι) * (lies D L₀ 0 + 6 * least D L₀ 𝒞 N + 2 * N * tail k D L₀⁻¹ + 4 * ∑ e ∈ range (m + 1), η e) := by
  set d : ℝ := 1 + Fintype.card ι with hd
  have d1 : 1 ≤ d := le_add_of_nonneg_right (Nat.cast_nonneg _)
  have p0 := fun e => hK.nn _ (pl.ask_mem e)
  have l0 := fun e => lies_nn hD h₀ (pl.semi e)
  have a0 := fun e => lies_nn hD h₀ (hK.semi _ (pl.ask_mem e))
  have t0 := tail_nn (k := k) hD h₀.inv.posSemidef
  have b0 := fun e : ℕ => least_nn hK hD h₀ (M := 2 ^ e) (by positivity)
  have start : ∫ ω, (v ω - μ 0 ω) ⬝ᵥ D *ᵥ (v ω - μ 0 ω) ∂P ≤ lies D L₀ 0 := by
    simp only [h.start]; rw [lies, add_zero]; exact (loss_said hD h.first).2
  have step : ∀ e, ∫ ω, (v ω - μ (e + 1) ω) ⬝ᵥ D *ᵥ (v ω - μ (e + 1) ω) ∂P ≤ d * lies D L₀ (keep e) := fun e => by
    have := stage_out hR hD h₀ (pl.semi e) (M := 2 ^ e) (by positivity) h.truth (h.met e) (h.noise e) h.first (h.law e) (h.old e) fun n ω y => by
      have h1 := h.told e n ω y
      have h2 := pl.less e y
      have e0 : (0 : ℝ) ≤ ((2 : ℝ) ^ e)⁻¹ := by positivity
      simp only [smul_mulVec, dotProduct_smul, smul_eq_mul] at h1 ⊢
      push_cast; exact (mul_le_mul_of_nonneg_left h2 e0).trans h1
    simpa only [h.next] using this
  have L : ∀ m : ℕ, ∑ e ∈ range (m + 1), ((ask e).2 + 2 ^ e * ∫ ω, (v ω - μ e ω) ⬝ᵥ D *ᵥ (v ω - μ e ω) ∂P) ≤
      d * (lies D L₀ 0 + 2 * ∑ e ∈ range m, least D L₀ 𝒞 (2 ^ e) + 2 * (2 ^ m - 1) * tail k D L₀⁻¹ + 4 * ∑ e ∈ range m, η e + (ask m).2) := fun m => by
    induction m with
    | zero =>
      have := lies_nn hD h₀ (G := 0) .zero
      simp only [zero_add, sum_range_one, sum_range_zero, pow_zero, one_mul, mul_zero, add_zero, sub_self, zero_mul]
      nlinarith [p0 0]
    | succ m ih =>
      rw [sum_range_succ]
      refine (add_le_add ih le_rfl).trans ?_
      have e0 : (0 : ℝ) < 2 ^ m := by positivity
      have h1 := mul_le_mul_of_nonneg_left (step m) (by positivity : (0 : ℝ) ≤ 2 ^ (m + 1))
      have h2 := pl.close m
      have h3 := pl.near m
      have h4 : (ask m).2 + 2 * (2 ^ m * lies D L₀ (keep m)) ≤ 2 * least D L₀ 𝒞 (2 ^ m) + 2 * (2 ^ m * tail k D L₀⁻¹) + 4 * η m := by linarith [p0 m]
      have h5 := mul_le_mul_of_nonneg_left h4 (zero_le_one.trans d1)
      have h6 := mul_le_mul_of_nonneg_right d1 (p0 (m + 1))
      rw [sum_range_succ, sum_range_succ (fun e => η e)]
      have e1 : (2 : ℝ) ^ (m + 1) = 2 * 2 ^ m := by ring
      rw [e1] at h1 ⊢
      nlinarith
  refine (L m).trans (mul_le_mul_of_nonneg_left ?_ (zero_le_one.trans d1))
  have hN' : (2 : ℝ) ^ m ≤ N := by exact_mod_cast hN
  have s := stages_sum hK hD h₀ m
  have mo := least_mono hK hD h₀ (by positivity) hN'
  have nr := pl.near m
  have a1 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 ^ m) (a0 m)
  have t1 : 2 * ((2 : ℝ) ^ m - 1) * tail k D L₀⁻¹ ≤ 2 * N * tail k D L₀⁻¹ := by gcongr; linarith
  rw [sum_range_succ]
  linarith [hη m]

/-- **Beside any agent on its whole record**, that asks by all its answers: `(1 + d) (7 V + 2 N tail + 4 slack)`. -/
theorem beside {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q] {R : Measure (ℕ → ρ → ℝ)} [IsProbabilityMeasure R] (hR : White R) (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hη : ∀ e, 0 ≤ η e) (pl : Plan k D L₀ 𝒞 η ask keep) {m₀ : ι → ℝ} {v : Ω → ι → ℝ} {μ : ℕ → Ω → ι → ℝ} {Z : ℕ → ℕ → Ω → ρ → ι → ℝ} {ξ : ℕ → Ω → ℕ → ρ → ℝ}
    (h : Lives P R L₀ ask keep m₀ v μ Z ξ) (m : ℕ) {N : ℕ} (hN : 2 ^ m ≤ N) {r : Ω' → ℕ → Matrix ι ι ℝ × ℝ} (hr : ∀ ω n, r ω n ∈ 𝒞) (i : Integrable (fun ω => ∑ n ∈ range N, ((r ω n).2 + lies D L₀ (∑ i ∈ range n, (r ω i).1))) Q) :
    ∑ e ∈ range (m + 1), ((ask e).2 + 2 ^ e * ∫ ω, (v ω - μ e ω) ⬝ᵥ D *ᵥ (v ω - μ e ω) ∂P) ≤
      (1 + Fintype.card ι) * (7 * ∫ ω, ∑ n ∈ range N, ((r ω n).2 + lies D L₀ (∑ i ∈ range n, (r ω i).1)) ∂Q + 2 * N * tail k D L₀⁻¹ + 4 * ∑ e ∈ range (m + 1), η e) := by
  refine (lived hR hK hD h₀ hη pl h m hN).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
  have low : ∀ b : ℝ, (∀ ω, b ≤ ∑ n ∈ range N, ((r ω n).2 + lies D L₀ (∑ i ∈ range n, (r ω i).1))) → b ≤ ∫ ω, ∑ n ∈ range N, ((r ω n).2 + lies D L₀ (∑ i ∈ range n, (r ω i).1)) ∂Q := fun b hb => by
    simpa using integral_mono (integrable_const b) i hb
  have f1 := low _ fun ω => (any_floor hK hD h₀ (hr ω) N).1
  have f2 := low _ fun ω => (any_floor hK hD h₀ (hr ω) N).2 (lt_of_lt_of_le (by positivity) hN)
  linarith
end Stage

/-! ### 5. Asks that are the ways lived -/

section Ways
variable {α ρ : Type*} [Fintype α] [DecidableEq α] [Fintype ρ] [DecidableEq ρ]

/-- Strays, priced. `X`: how much one strays in each direction of the acts, `∑ d dᵀ`; it tells `2 ∑ Z X Zᵀ` and costs `tr (H X)`. -/
def strays (Z : ρ → Matrix ι α ℝ) (H : Matrix α α ℝ) : Set (Matrix ι ι ℝ × ℝ) := {p | ∃ X : Matrix α α ℝ, X.PosSemidef ∧ p = ((2 : ℝ) • ∑ l, Z l * X * (Z l)ᵀ, (H * X).trace)}

theorem strays_priced (Z : ρ → Matrix ι α ℝ) {H : Matrix α α ℝ} (hH : H.PosSemidef) : Priced (strays Z H) where
  semi := by rintro _ ⟨X, hX, rfl⟩; exact (posSemidef_sum _ fun l _ => semi_mul hX (Z l)).smul (by norm_num)
  nn := by rintro _ ⟨X, hX, rfl⟩; exact tr_nn hH hX
  zero := ⟨0, .zero, by simp; rfl⟩
  add := by
    rintro _ ⟨X, hX, rfl⟩ _ ⟨X', hX', rfl⟩
    exact ⟨X + X', hX.add hX', by simp [Matrix.mul_add, Matrix.add_mul, sum_add_distrib, trace_add]⟩
  smul := by
    rintro _ ⟨X, hX, rfl⟩ c hc
    exact ⟨c • X, hX.smul hc, by simp [← smul_sum, trace_smul, smul_comm c (2 : ℝ)]⟩

/-- **A day of ways by the mean plus strays to both sides does it.** `x`: the best list by the mean that is lived by, `w`: the best in truth, `S` the strays, `X = Sᵀ S`. On the day's `2 |α|` ways the keys `c l + Z l a` tell at least what the stray is priced for, whatever the mean is; and all that is lost is what living by the mean loses on each way, and the price. -/
theorem ways (Z : ρ → Matrix ι α ℝ) (c : ρ → ι → ℝ) {H : Matrix α α ℝ} (S : Matrix α α ℝ) (x w : α → ℝ) :
    Under ((2 : ℝ) • ∑ l, Z l * (Sᵀ * S) * (Z l)ᵀ) (∑ j, ∑ l, (vecMulVec (c l + Z l *ᵥ (x + S j)) (c l + Z l *ᵥ (x + S j)) + vecMulVec (c l + Z l *ᵥ (x - S j)) (c l + Z l *ᵥ (x - S j)))) ∧
    ∑ j, (1 / 2 * ((x + S j - w) ⬝ᵥ H *ᵥ (x + S j - w)) + 1 / 2 * ((x - S j - w) ⬝ᵥ H *ᵥ (x - S j - w))) = 2 * Fintype.card α * (1 / 2 * ((x - w) ⬝ᵥ H *ᵥ (x - w))) + (H * (Sᵀ * S)).trace := by
  constructor
  · intro y
    have f : ∀ u : ι → ℝ, y ⬝ᵥ vecMulVec u u *ᵥ y = (u ⬝ᵥ y) ^ 2 := fun u => by
      rw [vecMulVec_mulVec]; simp only [op_smul_eq_smul, dotProduct_smul, smul_eq_mul]; rw [dotProduct_comm y u]; ring
    have e1 : y ⬝ᵥ ((2 : ℝ) • ∑ l, Z l * (Sᵀ * S) * (Z l)ᵀ) *ᵥ y = ∑ j, ∑ l, 2 * ((Z l *ᵥ S j) ⬝ᵥ y) ^ 2 := by
      rw [smul_mulVec, dotProduct_smul, sum_mulVec, dotProduct_sum, smul_eq_mul, mul_sum, sum_comm]
      refine sum_congr rfl fun l _ => ?_
      rw [form_mul, HeldPrice.form_root, dotProduct, mul_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [← sq]; congr 2
      change S j ⬝ᵥ _ = _
      rw [dotProduct_mulVec, vecMul_transpose]
    rw [e1, sum_mulVec, dotProduct_sum]
    refine sum_le_sum fun j _ => ?_
    rw [sum_mulVec, dotProduct_sum]
    refine sum_le_sum fun l _ => ?_
    rw [add_mulVec, dotProduct_add, f, f, mulVec_add, mulVec_sub, add_dotProduct, add_dotProduct, add_dotProduct, sub_dotProduct]
    nlinarith [sq_nonneg (c l ⬝ᵥ y + (Z l *ᵥ x) ⬝ᵥ y)]
  · have t : (H * (Sᵀ * S)).trace = ∑ j, S j ⬝ᵥ H *ᵥ S j := by rw [trace_mul_comm]; exact tr_rows S H
    have e : ∀ j, 1 / 2 * ((x + S j - w) ⬝ᵥ H *ᵥ (x + S j - w)) + 1 / 2 * ((x - S j - w) ⬝ᵥ H *ᵥ (x - S j - w)) = 2 * (1 / 2 * ((x - w) ⬝ᵥ H *ᵥ (x - w))) + S j ⬝ᵥ H *ᵥ S j := fun j => by
      rw [show x + S j - w = (x - w) + S j by abel, show x - S j - w = (x - w) - S j by abel]
      generalize x - w = a; generalize S j = s
      rw [mulVec_add, mulVec_sub, add_dotProduct, sub_dotProduct, dotProduct_add, dotProduct_add, dotProduct_sub, dotProduct_sub]; ring
    simp only [e]
    rw [sum_add_distrib, t, sum_const, card_univ, nsmul_eq_mul]; ring
end Ways
end WholeSum
end Bamdp

#print axioms Bamdp.WholeSum.bias_le
#print axioms Bamdp.WholeSum.whole
#print axioms Bamdp.WholeSum.whole_safe
#print axioms Bamdp.WholeSum.sketch
#print axioms Bamdp.WholeSum.forgets
#print axioms Bamdp.WholeSum.keeps_it
#print axioms Bamdp.WholeSum.any_floor
#print axioms Bamdp.WholeSum.plan_exists
#print axioms Bamdp.WholeSum.tail_full
#print axioms Bamdp.WholeSum.stage_careful
#print axioms Bamdp.WholeSum.stage_out
#print axioms Bamdp.WholeSum.lived
#print axioms Bamdp.WholeSum.beside
#print axioms Bamdp.WholeSum.strays_priced
#print axioms Bamdp.WholeSum.ways
