import BamdpHonestErase
import BamdpFar

/-!
# A reading of `BamdpHonestErase`

**Where `beside` holds the keys aren't needed.** `by_clock`: there no ask hangs on an answer, so what is known runs by the clock. A list made before the life (what to ask, with what gain to write) and the held mean, `d` numbers, live within `6 V*` and the slack, with no tail. The list is in the program, as `L₀`, `D`, `A` are. The keys are of use where what is told can't be known beforehand: keys that come by chance, or by the answers. `careful_life` holds in the first case, course by course (by hand); `beside` says nothing of either.

**The tail is the right one for what is SAID.** `said_floor`: no `k` keys say a doubt below it. `same_room`: so beside any holder of `k` keys, judged by its held doubt, the line is within `8` and the tail is no extra. It isn't a floor for what is LOST: see `by_clock`.

**`fooled` is a built rule.** `pays_only`: the line pays only for held doubt that falls; `fooled_says`: that rule's never does, so no line with a slack below the price of its ask is it. `living_mends`: if it also lives by its held mean and living tells its pay, the next mean is bounded whatever the last was: the walk is gone.

**Asks and erases by the answers, keys in any directions.** `told_again`, `true_loss`: a day's true loss is at most the held doubt times (the start's error by the held certainty + the sum of `tr ((Λ + T)⁻¹ T)`, what was told, by what was held then). So the harm is in what is told again after an erase, and it can be counted by the agent. With isotropic start and one telling of size `g` a day that is `d + n g / (1 + g)` at most, so nothing goes faster than `fooled` but by a factor about `4 (1 + g)`.

**Not in Lean.** Computed (300 lives, 3000 days): agents that live by the mean, or choose among eight ways by it, with `k = 1` of 2 or 2 of 8 keys, erases by the held doubt, lost at most what they said (.1 to 1.0 of it). Asks across the held mean each day, erases by the held doubt, no living: 1.1 times at a like start, but 8.3 times where the first spreads are `1` and `1 / 4`, and rising. One fixed axis, ask and erase each day and stop where the mean is far out: 1.5, 2.4, 3.2 times at `N` = 10³, 10⁴, 10⁵, so the logarithm of `axes_life` is real for some rule.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace HonestErase
namespace Checks
open PricedEpisodes (Under undo form_swap inv_under inv_form_ge)

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {D L₀ A : Matrix ι ι ℝ} {k : ℕ} {𝒦 : Set (Matrix ι ι ℝ)} {η : ℕ → ℝ} {Ts Gs : ℕ → Matrix ι ι ℝ}

/-! ### The tail: a floor for what is said -/

/-- **A held doubt with `k` keys is never below the tail**, whatever was told and wherever the keys lie. -/
theorem said_floor (hD : D.PosSemidef) (h₀ : L₀.PosDef) {G : Matrix ι ι ℝ} (hG : G.PosSemidef) (hk : G.rank ≤ k) : tail k D L₀⁻¹ ≤ lies D L₀ G := by
  have hP := h₀.add_posSemidef hG
  have u0 : L₀⁻¹ * L₀ = 1 := nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 h₀.isUnit)
  have u1 : (L₀ + G)⁻¹ * (L₀ + G) = 1 := nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 hP.isUnit)
  have s1 : ((L₀ + G)⁻¹)ᵀ = (L₀ + G)⁻¹ := by simpa using hP.inv.1.eq
  have s0 : L₀ᵀ = L₀ := by simpa using h₀.1.eq
  have e : 1 - (L₀ + G)⁻¹ * G = (L₀ + G)⁻¹ * L₀ := by rw [← u1, Matrix.mul_add]; abel
  refine (tail_le (k := k) hD h₀.inv.posSemidef (L := (L₀ + G)⁻¹ * G) ((rank_mul_le_right _ _).trans hk)).trans ?_
  have f : (1 - (L₀ + G)⁻¹ * G) * L₀⁻¹ * (1 - (L₀ + G)⁻¹ * G)ᵀ = (L₀ + G)⁻¹ * L₀ * ((L₀ + G)⁻¹)ᵀ := by
    rw [e, transpose_mul, s0]
    calc _ = (L₀ + G)⁻¹ * (L₀ * (L₀⁻¹ * L₀)) * ((L₀ + G)⁻¹)ᵀ := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [u0, Matrix.mul_one]
  rw [misses, f, lies]
  refine tr_mono hD fun y => ?_
  rw [form_mul, s1]
  set z := (L₀ + G)⁻¹ *ᵥ y with hz
  have h1 : z ⬝ᵥ (L₀ + G) *ᵥ z = y ⬝ᵥ (L₀ + G)⁻¹ *ᵥ y := by
    rw [hz, (undo hP y).1, dotProduct_comm]
  rw [← h1, add_mulVec, dotProduct_add]; linarith [form_nn hG z]

/-- **Beside any holder of `k` keys the tail is no extra.** `Gr n` is what another holds on day `n`: any `k` keys, no more certainty than it was told. The line pays at most `8` times what that other pays by ITS held doubt. -/
theorem same_room (hK : Asks 𝒦) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hA : A.PosSemidef) (hη : ∀ n, 0 ≤ η n) (h : Line k D L₀ A 𝒦 η Ts Gs) {N : ℕ} (hN : 0 < N)
    {Tr Gr : ℕ → Matrix ι ι ℝ} (hTr : ∀ n, Tr n ∈ 𝒦) (hGr : ∀ n, (Gr n).PosSemidef) (hr : ∀ n, (Gr n).rank ≤ k) (less : ∀ n, Under (Gr n) (∑ i ∈ range n, Tr i)) :
    ∑ n ∈ range N, ((A * Ts n).trace + lies D L₀ (Gs n)) ≤ 8 * ∑ n ∈ range N, ((A * Tr n).trace + lies D L₀ (Gr n)) + 3 * ∑ n ∈ range N, η n := by
  have mem : ∀ n, ∑ i ∈ range n, Tr i ∈ 𝒦 := fun n => by
    induction n with
    | zero => simpa using hK.zero
    | succ n ih => rw [sum_range_succ]; exact hK.add _ ih _ (hTr n)
  have H := held hK hD h₀ hA hη h N
  obtain ⟨f1, f2⟩ := any_floor hK hD h₀ hA hTr N
  have up : ∑ n ∈ range N, ((A * Tr n).trace + lies D L₀ (∑ i ∈ range n, Tr i)) ≤ ∑ n ∈ range N, ((A * Tr n).trace + lies D L₀ (Gr n)) :=
    sum_le_sum fun n _ => add_le_add le_rfl (lies_anti hD h₀ (hGr n) (hK.semi _ (mem n)) (less n))
  have tl : N * tail k D L₀⁻¹ ≤ ∑ n ∈ range N, ((A * Tr n).trace + lies D L₀ (Gr n)) := by
    calc _ = ∑ n ∈ range N, tail k D L₀⁻¹ := by simp
      _ ≤ _ := sum_le_sum fun n _ => by have := said_floor hD h₀ (hGr n) (hr n); have := tr_nn hA (hK.semi _ (hTr n)); linarith
  have := f2 hN
  linarith

/-! ### By the clock, no keys at all -/

/-- **One mean and a clock, and no tail.** What to ask, `T n`, and the write's gain, `C n`, are fixed before the life begins: they are a list in the program. Held in the life is the mean alone, `d` numbers. It pays at most six times what any agent pays that holds its whole record and asks by its answers, and the slack. -/
theorem by_clock {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {P : Measure Ω} [IsProbabilityMeasure P] {Q : Measure Ω'} [IsProbabilityMeasure Q]
    (hK : Asks 𝒦) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hA : A.PosSemidef) (hη : ∀ n, 0 < η n) :
    ∃ T C : ℕ → Matrix ι ι ℝ, (∀ n, T n ∈ 𝒦) ∧ ∀ N : ℕ, 0 < N → ∀ (v : Ω → ι → ℝ) (m ν : ℕ → Ω → ι → ℝ), Careful P (fun ω => v ω - m 0 ω) L₀⁻¹ → (∀ n, Careful P (ν n) (T n)) →
      (∀ n (x y : ι → ℝ), ∫ ω, (x ⬝ᵥ (v ω - m 0 ω)) * (y ⬝ᵥ ν n ω) ∂P = 0) → (∀ n j, n < j → ∀ x y : ι → ℝ, ∫ ω, (x ⬝ᵥ ν n ω) * (y ⬝ᵥ ν j ω) ∂P = 0) →
      (∀ n ω, m (n + 1) ω = m n ω + C n *ᵥ (T n *ᵥ v ω + ν n ω - T n *ᵥ m n ω)) →
      ∀ Tr : Ω' → ℕ → Matrix ι ι ℝ, (∀ ω n, Tr ω n ∈ 𝒦) → Integrable (fun ω => ∑ n ∈ range N, ((A * Tr ω n).trace + lies D L₀ (∑ i ∈ range n, Tr ω i))) Q →
      ∑ n ∈ range N, ((A * T n).trace + ∫ ω, (v ω - m n ω) ⬝ᵥ D *ᵥ (v ω - m n ω) ∂P) ≤
        6 * ∫ ω, ∑ n ∈ range N, ((A * Tr ω n).trace + lies D L₀ (∑ i ∈ range n, Tr ω i)) ∂Q + 3 * ∑ n ∈ range N, η n := by
  obtain ⟨T, G, h⟩ := line_exists hK hD h₀ hA (Fintype.card ι) hη
  refine ⟨T, fun n => (L₀ + G n + T n)⁻¹, h.ask, fun N hN v m ν hv hν new₀ new told Tr hTr i => ?_⟩
  have t : tail (Fintype.card ι) D L₀⁻¹ ≤ 0 := (tail_le hD h₀.inv.posSemidef (L := 1) (rank_le_card_width _)).trans (by simp [misses])
  have := beside hK hD h₀ hA (fun n => (hη n).le) h hN hv hν new₀ new told hTr i
  have : 2 * (N : ℝ) * tail (Fintype.card ι) D L₀⁻¹ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) t
  linarith

/-! ### If the agent lives by its mean -/

/-- **The line pays only for doubt that falls.** What it asks on day `n` costs at most `n + 1` times what its held doubt loses that day, and the slack. So it doesn't ask for what it lets go the same day. -/
theorem pays_only (hK : Asks 𝒦) (h : Line k D L₀ A 𝒦 η Ts Gs) (n : ℕ) : (A * Ts n).trace ≤ (n + 1) * (lies D L₀ (Gs n) - lies D L₀ (Gs (n + 1))) + η n := by
  have := h.least n 0 hK.zero (Gs n) (h.semi n) (h.small n) (fun y => by simp)
  rw [Matrix.mul_zero, trace_zero] at this; linarith

/-- What the rule of `fooled` says it doesn't know is the same every day, `2 - g / (1 + g)`: by its own account its asks buy nothing. -/
theorem fooled_says {g : ℝ} (hg : 0 ≤ g) (x : Fin 2 → ℝ) : lies 1 1 (keeps g x) = 2 - g / (1 + g) := by
  have g1 : 0 < 1 + g := by linarith
  have au := along_unit x
  obtain ⟨u, hu⟩ : ∃ u, u = g / (1 + g) := ⟨_, rfl⟩
  have u1 : u * (1 + g) = g := by rw [hu, div_mul_cancel₀ _ g1.ne']
  have inv : (1 + keeps g x)⁻¹ = 1 - u • vecMulVec (along x) (along x) := by
    refine inv_eq_right_inv ?_
    ext i j; fin_cases i <;> fin_cases j <;> simp [keeps, Matrix.mul_apply, Fin.sum_univ_two, vecMulVec_apply]
    · linear_combination -along x 0 ^ 2 * u1 - g * u * along x 0 ^ 2 * au
    · linear_combination -along x 0 * along x 1 * u1 - g * u * along x 0 * along x 1 * au
    · linear_combination -along x 0 * along x 1 * u1 - g * u * along x 0 * along x 1 * au
    · linear_combination -along x 1 ^ 2 * u1 - g * u * along x 1 ^ 2 * au
  rw [lies, inv, ← hu, Matrix.one_mul]
  simp [trace, Fin.sum_univ_two, vecMulVec_apply]; linear_combination u * au

lemma sizes {g r u w va vc x y : ℝ} (hg : 0 ≤ g) (r0 : 0 ≤ r) (u1 : u * (1 + g) = 1) (w1 : w * (1 + g + r ^ 2) = 1) :
    (w * ((1 + g) * r) + w * r ^ 2 * va + w * r * y) ^ 2 + (u * g * vc + u * √g * x) ^ 2 ≤ 3 / 4 * (1 + g) + 3 * (va ^ 2 + vc ^ 2) + x ^ 2 / 2 + 3 / 4 * y ^ 2 := by
  have g1 : 0 < 1 + g := by linarith
  have w0 : 0 < w := pos_of_mul_pos_left (by rw [w1]; exact one_pos) (by positivity : 0 ≤ 1 + g + r ^ 2)
  have u0 : 0 < u := pos_of_mul_pos_left (by rw [u1]; exact one_pos) g1.le
  have rt := Real.sq_sqrt hg
  have b1 : (w * ((1 + g) * r)) ^ 2 ≤ (1 + g) / 4 := by
    have : (1 + g) / 4 - (w * ((1 + g) * r)) ^ 2 = (1 + g) / 4 * (w * (1 + g - r ^ 2)) ^ 2 := by
      linear_combination -(1 + g) / 4 * (w * (1 + g + r ^ 2) + 1) * w1
    have := mul_nonneg (div_pos g1 (by norm_num : (0 : ℝ) < 4)).le (sq_nonneg (w * (1 + g - r ^ 2))); linarith
  have b2 : (w * r ^ 2) ^ 2 ≤ 1 := by
    have h1 : 0 ≤ w * r ^ 2 := by positivity
    have h2 : w * r ^ 2 ≤ 1 := by nlinarith
    nlinarith
  have b3 : (w * r) ^ 2 ≤ 1 / 4 := by
    have h1 : 0 ≤ w * r := by positivity
    have h2 : w * r ≤ 1 / 2 := by nlinarith [mul_nonneg w0.le (sq_nonneg (r - 1)), mul_nonneg w0.le hg]
    nlinarith
  have c1 : (u * g) ^ 2 ≤ 1 := by
    have h1 : 0 ≤ u * g := by positivity
    have h2 : u * g ≤ 1 := by nlinarith
    nlinarith
  have c2 : (u * √g) ^ 2 ≤ 1 / 4 := by
    have : 1 / 4 - (u * √g) ^ 2 = (u * (1 - g)) ^ 2 / 4 := by linear_combination -(u * (1 + g) + 1) / 4 * u1 - u ^ 2 * rt
    have := sq_nonneg (u * (1 - g)); linarith
  have P : (w * ((1 + g) * r) + w * r ^ 2 * va + w * r * y) ^ 2 ≤ 3 * ((w * ((1 + g) * r)) ^ 2 + (w * r ^ 2) ^ 2 * va ^ 2 + (w * r) ^ 2 * y ^ 2) := by
    nlinarith [sq_nonneg (w * ((1 + g) * r) - w * r ^ 2 * va), sq_nonneg (w * ((1 + g) * r) - w * r * y), sq_nonneg (w * r ^ 2 * va - w * r * y)]
  have Q : (u * g * vc + u * √g * x) ^ 2 ≤ 2 * ((u * g) ^ 2 * vc ^ 2 + (u * √g) ^ 2 * x ^ 2) := by
    nlinarith [sq_nonneg (u * g * vc - u * √g * x)]
  have := mul_le_mul_of_nonneg_right b2 (sq_nonneg va)
  have := mul_le_mul_of_nonneg_right b3 (sq_nonneg y)
  have := mul_le_mul_of_nonneg_right c1 (sq_nonneg vc)
  have := mul_le_mul_of_nonneg_right c2 (sq_nonneg x)
  linarith [sq_nonneg vc]

/-- **An agent that lives by its mean isn't fooled this way.** The rule of `fooled`, key along the held mean, ask of size `g` across it, and one thing more: the act is the held mean, and living it tells its pay, `m mᵀ` with noise of size one. From ANY held mean, however far off, the next is within a bound that has nothing of the past in it. A great mean tells much about itself. (`x`, `y`: the two noises.) -/
theorem living_mends {g : ℝ} (hg : 0 ≤ g) (v m m' : Fin 2 → ℝ) (x y : ℝ)
    (told : m' = m + (1 + keeps g m + (asks g m + vecMulVec m m))⁻¹ *ᵥ ((asks g m + vecMulVec m m) *ᵥ v + ((√g * x) • across m + y • m) - (asks g m + vecMulVec m m) *ᵥ m)) :
    m' ⬝ᵥ m' ≤ 3 / 4 * (1 + g) + 3 * (v ⬝ᵥ v) + x ^ 2 / 2 + 3 / 4 * y ^ 2 := by
  set r : ℝ := √(m 0 ^ 2 + m 1 ^ 2) with hr
  have r0 : 0 ≤ r := Real.sqrt_nonneg _
  set a := along m with ha
  have au : a 0 ^ 2 + a 1 ^ 2 = 1 := along_unit m
  have ma : m = r • a := by
    rw [ha, along]; split_ifs with h
    · have : r = 0 := by rw [hr, h]; simp
      rw [this, h]; simp
    · have : r ≠ 0 := by
        intro h0
        have := (Real.sqrt_eq_zero (by positivity)).1 h0
        exact h (by ext i; fin_cases i <;> simp <;> nlinarith [sq_nonneg (m 0), sq_nonneg (m 1)])
      rw [smul_smul, mul_inv_cancel₀ this, one_smul]
  have ac0 : across m 0 = -a 1 := by simp [across, ha]
  have ac1 : across m 1 = a 0 := by simp [across, ha]
  have g1 : 0 < 1 + g := by linarith
  have p1 : 0 < 1 + g + r ^ 2 := by positivity
  set va := a 0 * v 0 + a 1 * v 1 with hva
  set vc := -a 1 * v 0 + a 0 * v 1 with hvc
  obtain ⟨u, hu⟩ : ∃ u, u = (1 + g)⁻¹ := ⟨_, rfl⟩
  obtain ⟨w, hw⟩ : ∃ w, w = (1 + g + r ^ 2)⁻¹ := ⟨_, rfl⟩
  have u1 : u * (1 + g) = 1 := by rw [hu, inv_mul_cancel₀ g1.ne']
  have w1 : w * (1 + g + r ^ 2) = 1 := by rw [hw, inv_mul_cancel₀ p1.ne']
  have m0 : m 0 = r * a 0 := by simpa using congrFun ma 0
  have m1 : m 1 = r * a 1 := by simpa using congrFun ma 1
  have inv : (1 + keeps g m + (asks g m + vecMulVec m m))⁻¹ = u • vecMulVec (across m) (across m) + w • vecMulVec a a := by
    refine inv_eq_right_inv ?_
    rw [← add_assoc, add_assoc 1, all_told]
    ext i j; fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two, vecMulVec_apply, ac0, ac1, m0, m1]
    · linear_combination a 1 ^ 2 * u1 + a 0 ^ 2 * w1 + (r ^ 2 * w * a 0 ^ 2 + 1) * au
    · linear_combination -a 0 * a 1 * u1 + a 0 * a 1 * w1 + r ^ 2 * w * a 0 * a 1 * au
    · linear_combination -a 0 * a 1 * u1 + a 0 * a 1 * w1 + r ^ 2 * w * a 0 * a 1 * au
    · linear_combination a 0 ^ 2 * u1 + a 1 ^ 2 * w1 + (r ^ 2 * w * a 1 ^ 2 + 1) * au
  have V : ∀ b y : Fin 2 → ℝ, vecMulVec b b *ᵥ y = (b 0 * y 0 + b 1 * y 1) • b := fun b y => by
    ext i; simp [vecMulVec_mulVec, dotProduct, Fin.sum_univ_two]; ring
  set p : ℝ := w * ((1 + g) * r) + w * r ^ 2 * va + w * r * y with hp
  set q : ℝ := u * g * vc + u * √g * x with hq
  have X : (asks g m + vecMulVec m m) *ᵥ v + ((√g * x) • across m + y • m) - (asks g m + vecMulVec m m) *ᵥ m = (g * vc + √g * x) • across m + (r ^ 2 * va + r * y - r ^ 3) • a := by
    have e : ∀ y, asks g m *ᵥ y = (g * (across m 0 * y 0 + across m 1 * y 1)) • across m := fun y => by rw [asks, smul_mulVec, V, smul_smul]
    rw [add_mulVec, add_mulVec, e, e, V, V, across_perp]
    ext i
    have mi : m i = r * a i := by simpa using congrFun ma i
    simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, mi, ac0, ac1, m0, m1]
    linear_combination -r ^ 3 * a i * au
  have res : ∀ i, m' i = p * a i + q * across m i := fun i => by
    have mi : m i = r * a i := by simpa using congrFun ma i
    rw [told, inv, X, add_mulVec, smul_mulVec, smul_mulVec, V, V]
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, mi, ac0, ac1]
    linear_combination (g * vc + √g * x) * u * across m i * au + (w * (r ^ 2 * va + r * y - r ^ 3) * a i) * au - r * a i * w1
  have dot : m' ⬝ᵥ m' = p ^ 2 + q ^ 2 := by
    simp only [dotProduct, Fin.sum_univ_two, res, ac0, ac1]; linear_combination (p ^ 2 + q ^ 2) * au
  have vv : v ⬝ᵥ v = va ^ 2 + vc ^ 2 := by
    simp only [dotProduct, Fin.sum_univ_two, hva, hvc]; linear_combination -(v 0 ^ 2 + v 1 ^ 2) * au
  rw [dot, vv]; have := sizes hg r0 (y := y) (va := va) (vc := vc) (x := x) u1 w1; rw [hp, hq]; linarith

/-! ### If asks and erases go by the answers: what is told again -/

lemma form_nats {κ : Type*} [Fintype κ] [DecidableEq κ] {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {ξ : Ω → κ → ℝ} (h : Careful P ξ 1) (S : Matrix ι κ ℝ) : Careful P (fun ω => S *ᵥ ξ ω) (S * Sᵀ) := by
  refine ⟨fun i => lp h.1 (S i), fun x => ?_⟩
  have := h.2 (Sᵀ *ᵥ x)
  have e := form_mul S 1 x
  rw [Matrix.mul_one] at e; rw [e]
  refine le_trans (le_of_eq (integral_congr_ae (.of_forall fun ω => ?_))) this
  simp only; rw [dotProduct_mulVec, ← mulVec_transpose]

/-- The step, as an integral that needs no word on what may be summed. -/
lemma step {κ : Type*} [Fintype κ] [DecidableEq κ] {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {ξ : Ω → κ → ℝ} (h : Careful P ξ 1) (z : ∀ j, ∫ ω, ξ ω j ∂P = 0)
    {Λ : Matrix ι ι ℝ} (hΛ : Λ.PosDef) (S : Matrix ι κ ℝ) (e : ι → ℝ) :
    ∫⁻ ω, ENNReal.ofReal ((Λ *ᵥ e - S *ᵥ ξ ω) ⬝ᵥ (Λ + S * Sᵀ)⁻¹ *ᵥ (Λ *ᵥ e - S *ᵥ ξ ω)) ∂P ≤ ENNReal.ofReal (e ⬝ᵥ Λ *ᵥ e) + ENNReal.ofReal ((Λ + S * Sᵀ)⁻¹ * (S * Sᵀ)).trace := by
  have hT := semi_sq S
  have hP := hΛ.add_posSemidef hT
  have c := form_nats h S
  have n0 : ∀ ω, 0 ≤ (Λ *ᵥ e - S *ᵥ ξ ω) ⬝ᵥ (Λ + S * Sᵀ)⁻¹ *ᵥ (Λ *ᵥ e - S *ᵥ ξ ω) := fun ω => form_nn hP.inv.posSemidef _
  have I : Integrable (fun ω => (Λ *ᵥ e - S *ᵥ ξ ω) ⬝ᵥ (Λ + S * Sᵀ)⁻¹ *ᵥ (Λ *ᵥ e - S *ᵥ ξ ω)) P := by
    obtain ⟨R, hR⟩ := HeldPrice.root hP.inv.posSemidef
    simp only [hR, HeldPrice.form_root]
    simp only [dotProduct]
    refine integrable_finsetSum _ fun i _ => ?_
    have : MemLp (fun ω => (R *ᵥ (Λ *ᵥ e - S *ᵥ ξ ω)) i) 2 P := by
      have := (memLp_const (μ := P) (p := 2) (R i ⬝ᵥ Λ *ᵥ e)).sub (lp c.1 (R i))
      refine this.congr_norm ?_ ?_
      · exact (this.aestronglyMeasurable.congr (.of_forall fun ω => by simp [mulVec, dotProduct_sub]))
      · exact .of_forall fun ω => by simp [mulVec, dotProduct_sub]
    exact this.integrable_mul this
  have z' : ∀ y : ι → ℝ, ∫ ω, y ⬝ᵥ S *ᵥ ξ ω ∂P = 0 := fun y => by
    have e : ∀ ω, y ⬝ᵥ S *ᵥ ξ ω = ∑ j, (Sᵀ *ᵥ y) j * ξ ω j := fun ω => by rw [dotProduct_mulVec, ← mulVec_transpose]; rfl
    simp only [e]
    rw [integral_finsetSum _ fun j _ => ((h.1 j).integrable one_le_two).const_mul _]
    exact sum_eq_zero fun j _ => by rw [integral_const_mul, z, mul_zero]
  rw [← ofReal_integral_eq_lintegral_ofReal I (.of_forall n0), ← ENNReal.ofReal_add (form_nn hΛ.posSemidef _) (tr_nn hP.inv.posSemidef hT)]
  exact ENNReal.ofReal_le_ofReal (nats hΛ hT c z')

lemma entries {Ω α β : Type*} [MeasurableSpace Ω] (M : Ω → Matrix α β ℝ) (h : Measurable M) (a b) : Measurable fun ω => M ω a b := (measurable_pi_apply b).comp ((measurable_pi_apply a).comp h)

/-- **Asks and erases by anything at all, keys in any directions.** `Λ n` is what is held as certainty, `S Sᵀ` what is told on day `n`; both may hang on all that was. The error by the held certainty is at most that of the start and the sum of `tr ((Λ + T)⁻¹ T)`: what each telling was worth by what was held when it came. Only what was erased can be told again, so without erases that sum is at most about `d log N`; with them it can grow by the day, as in `fooled`. -/
theorem told_again {κ : Type*} [Fintype κ] [DecidableEq κ] {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsProbabilityMeasure P] (ℱ : Filtration ℕ mΩ)
    {Λ : ℕ → Ω → Matrix ι ι ℝ} {S : ℕ → Ω → Matrix ι κ ℝ} {e : ℕ → Ω → ι → ℝ} {ξ : ℕ → Ω → κ → ℝ} (hΛ : ∀ n ω, (Λ n ω).PosDef)
    (mΛ : ∀ n, Measurable[ℱ n] (Λ n)) (mS : ∀ n, Measurable[ℱ n] (S n)) (me : ∀ n, Measurable[ℱ n] (e n)) (mξ : ∀ n, Measurable (ξ n))
    (ind : ∀ n, Indep (ℱ n) (MeasurableSpace.comap (ξ n) inferInstance) P) (one : ∀ n, Careful P (ξ n) 1) (z : ∀ n j, ∫ ω, ξ n ω j ∂P = 0)
    (told : ∀ n ω, e (n + 1) ω = (Λ n ω + S n ω * (S n ω)ᵀ)⁻¹ *ᵥ (Λ n ω *ᵥ e n ω - S n ω *ᵥ ξ n ω)) (less : ∀ n ω, Under (Λ (n + 1) ω) (Λ n ω + S n ω * (S n ω)ᵀ)) (n : ℕ) :
    ∫⁻ ω, ENNReal.ofReal (e n ω ⬝ᵥ Λ n ω *ᵥ e n ω) ∂P ≤ ∫⁻ ω, ENNReal.ofReal (e 0 ω ⬝ᵥ Λ 0 ω *ᵥ e 0 ω) ∂P + ∑ j ∈ range n, ∫⁻ ω, ENNReal.ofReal ((Λ j ω + S j ω * (S j ω)ᵀ)⁻¹ * (S j ω * (S j ω)ᵀ)).trace ∂P := by
  induction n with
  | zero => simp
  | succ n ih =>
    let Z : Ω → Matrix ι ι ℝ := fun ω => (Λ n ω + S n ω * (S n ω)ᵀ)⁻¹
    have ev := @entries Ω ι κ (ℱ n)
    have ev' := @entries Ω ι ι (ℱ n)
    have mT : Measurable[ℱ n] fun ω => Λ n ω + S n ω * (S n ω)ᵀ := by
      refine @Measurable.of_eval _ _ _ (ℱ n) _ _ fun a => @Measurable.of_eval _ _ _ (ℱ n) _ _ fun b => ?_
      simp only [Matrix.add_apply, Matrix.mul_apply, transpose_apply]
      exact (ev' _ (mΛ n) a b).add (Finset.measurable_fun_sum _ fun j _ => (ev _ (mS n) a j).mul (ev _ (mS n) b j))
    have mZ : Measurable[ℱ n] Z := @Gaussian.meas_inv _ _ _ _ (ℱ n) _ mT
    let p : Ω → (ι → ℝ) × (ι → κ → ℝ) × (ι → ι → ℝ) := fun ω => (Λ n ω *ᵥ e n ω, S n ω, Z ω)
    have mp : Measurable[ℱ n] p := by
      refine Measurable.prodMk ?_ (Measurable.prodMk (mS n) mZ)
      refine @Measurable.of_eval _ _ _ (ℱ n) _ _ fun a => ?_
      simp only [mulVec, dotProduct]
      exact Finset.measurable_fun_sum _ fun j _ => (ev' _ (mΛ n) a j).mul ((measurable_pi_apply j).comp (me n))
    let F : ((ι → ℝ) × (ι → κ → ℝ) × (ι → ι → ℝ)) × (κ → ℝ) → ℝ≥0∞ := fun q => ENNReal.ofReal ((q.1.1 - of q.1.2.1 *ᵥ q.2) ⬝ᵥ of q.1.2.2 *ᵥ (q.1.1 - of q.1.2.1 *ᵥ q.2))
    have hF : Measurable F := by
      simp only [F, mulVec, dotProduct, Pi.sub_apply, of_apply]; fun_prop
    have mp' : Measurable p := mp.mono (ℱ.le n) le_rfl
    have hI : IndepFun p (ξ n) P := by rw [IndepFun_iff_Indep]; exact indep_of_indep_of_le_left (ind n) mp.comap_le
    have p1 : ∀ ω, ENNReal.ofReal (e (n + 1) ω ⬝ᵥ Λ (n + 1) ω *ᵥ e (n + 1) ω) ≤ F (p ω, ξ n ω) := fun ω => by
      refine ENNReal.ofReal_le_ofReal ((less n ω _).trans (le_of_eq ?_))
      have hP := (hΛ n ω).add_posSemidef (semi_sq (S n ω))
      rw [told, (undo hP _).1, dotProduct_comm]; rfl
    have mt : Measurable fun ω => ENNReal.ofReal ((Λ n ω + S n ω * (S n ω)ᵀ)⁻¹ * (S n ω * (S n ω)ᵀ)).trace := by
      refine Measurable.ennreal_ofReal ?_
      simp only [trace, diag_apply, Matrix.mul_apply, transpose_apply]
      have mZ' := fun a b => (ev' _ mZ a b).mono (ℱ.le n) le_rfl
      have mS' := fun a b => (ev _ (mS n) a b).mono (ℱ.le n) le_rfl
      exact Finset.measurable_fun_sum _ fun a _ => Finset.measurable_fun_sum _ fun b _ => (mZ' a b).mul (Finset.measurable_fun_sum _ fun c _ => (mS' b c).mul (mS' a c))
    calc _ ≤ ∫⁻ ω, F (p ω, ξ n ω) ∂P := lintegral_mono p1
      _ = ∫⁻ q, F q ∂((P.map p).prod (P.map (ξ n))) := by
          rw [← (indepFun_iff_map_prod_eq_prod_map_map mp'.aemeasurable (mξ n).aemeasurable).1 hI, lintegral_map hF (mp'.prodMk (mξ n))]
      _ = ∫⁻ ω, ∫⁻ ω', F (p ω, ξ n ω') ∂P ∂P := by
          have : IsProbabilityMeasure (P.map (ξ n)) := ⟨by rw [Measure.map_apply (mξ n) MeasurableSet.univ]; simp⟩
          rw [lintegral_prod _ hF.aemeasurable, lintegral_map hF.lintegral_prod_right' mp']
          refine lintegral_congr fun ω => ?_
          exact lintegral_map (f := fun y => F (p ω, y)) (hF.comp measurable_prodMk_left) (mξ n)
      _ ≤ ∫⁻ ω, (ENNReal.ofReal (e n ω ⬝ᵥ Λ n ω *ᵥ e n ω) + ENNReal.ofReal ((Λ n ω + S n ω * (S n ω)ᵀ)⁻¹ * (S n ω * (S n ω)ᵀ)).trace) ∂P := lintegral_mono fun ω => step (one n) (z n) (hΛ n ω) (S n ω) (e n ω)
      _ ≤ _ := by rw [lintegral_add_right _ mt, sum_range_succ, ← add_assoc]; gcongr

/-- One day's loss, on each record: the held doubt times the error by the held certainty. -/
lemma day_loss (hD : D.PosSemidef) {Λ : Matrix ι ι ℝ} (hΛ : Λ.PosDef) (e : ι → ℝ) : e ⬝ᵥ D *ᵥ e ≤ (D * Λ⁻¹).trace * (e ⬝ᵥ Λ *ᵥ e) := by
  obtain ⟨R, rfl⟩ := HeldPrice.root hD
  rw [HeldPrice.form_root, tr_rows, sum_mul, dotProduct]
  refine sum_le_sum fun i _ => ?_
  have := Far.cauchy hΛ e (R i)
  rw [mulVec, dotProduct_comm (R i) e, ← sq]; linarith

/-- **So the true loss of a day is at most the held doubt times (the start's error and what was told again).** `B`: a bound on what is said that day. -/
theorem true_loss {κ : Type*} [Fintype κ] [DecidableEq κ] {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω} [IsProbabilityMeasure P] (ℱ : Filtration ℕ mΩ) (hD : D.PosSemidef)
    {Λ : ℕ → Ω → Matrix ι ι ℝ} {S : ℕ → Ω → Matrix ι κ ℝ} {e : ℕ → Ω → ι → ℝ} {ξ : ℕ → Ω → κ → ℝ} (hΛ : ∀ n ω, (Λ n ω).PosDef)
    (mΛ : ∀ n, Measurable[ℱ n] (Λ n)) (mS : ∀ n, Measurable[ℱ n] (S n)) (me : ∀ n, Measurable[ℱ n] (e n)) (mξ : ∀ n, Measurable (ξ n))
    (ind : ∀ n, Indep (ℱ n) (MeasurableSpace.comap (ξ n) inferInstance) P) (one : ∀ n, Careful P (ξ n) 1) (z : ∀ n j, ∫ ω, ξ n ω j ∂P = 0)
    (told : ∀ n ω, e (n + 1) ω = (Λ n ω + S n ω * (S n ω)ᵀ)⁻¹ *ᵥ (Λ n ω *ᵥ e n ω - S n ω *ᵥ ξ n ω)) (less : ∀ n ω, Under (Λ (n + 1) ω) (Λ n ω + S n ω * (S n ω)ᵀ)) (n : ℕ)
    {B : ℝ} (hB : ∀ ω, (D * (Λ n ω)⁻¹).trace ≤ B) :
    ∫⁻ ω, ENNReal.ofReal (e n ω ⬝ᵥ D *ᵥ e n ω) ∂P ≤ ENNReal.ofReal B * (∫⁻ ω, ENNReal.ofReal (e 0 ω ⬝ᵥ Λ 0 ω *ᵥ e 0 ω) ∂P + ∑ j ∈ range n, ∫⁻ ω, ENNReal.ofReal ((Λ j ω + S j ω * (S j ω)ᵀ)⁻¹ * (S j ω * (S j ω)ᵀ)).trace ∂P) := by
  refine le_trans ?_ (mul_le_mul_right (told_again ℱ hΛ mΛ mS me mξ ind one z told less n) _)
  rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun ω => ?_
  have q := form_nn (hΛ n ω).posSemidef (e n ω)
  rw [← ENNReal.ofReal_mul ((tr_nn hD (hΛ n ω).inv.posSemidef).trans (hB ω))]
  exact ENNReal.ofReal_le_ofReal ((day_loss hD (hΛ n ω) _).trans (mul_le_mul_of_nonneg_right (hB ω) q))
end Checks
end HonestErase
end Bamdp

#print axioms Bamdp.HonestErase.Checks.said_floor
#print axioms Bamdp.HonestErase.Checks.same_room
#print axioms Bamdp.HonestErase.Checks.by_clock
#print axioms Bamdp.HonestErase.Checks.pays_only
#print axioms Bamdp.HonestErase.Checks.fooled_says
#print axioms Bamdp.HonestErase.Checks.living_mends
#print axioms Bamdp.HonestErase.Checks.told_again
#print axioms Bamdp.HonestErase.Checks.true_loss
