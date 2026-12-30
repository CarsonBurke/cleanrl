import IndexForecast
import IndexPairPotential

/-!
# What it costs to retain ordinary signs in order of evidence

Item 311. Each fresh row is compressed before its use. Knowledge of
past rounds is free. The retained subset is fixed before seeing the row.
The comparison reader knows the one relevant coordinate.

The same compressed posterior prices both uncertainty in the name and
failure to hold the relevant fresh sign. Summing these prices costs
at most log N + (36/35)(N−1)/R for a uniform name and 0 < ρ < 1.
The argument uses no waiting schedule, stopping time or chosen horizon.
-/

namespace EvidenceRanks
open Finset hiding expect
open IndexForecast IndexPairPotential FreshIndexSigns
noncomputable section

variable {I : Type*} [Fintype I] [DecidableEq I]
  {π : I → ℝ} {ρ : ℝ} {R : ℕ}

/-- Any resolution of ties is allowed. -/
def Ranked (π : I → ℝ) (A : Finset I) : Prop :=
  ∀ i ∉ A, ∀ j ∈ A, π i ≤ π j

/-- With the posterior fixed, the best retained coordinates for the
immediate squared forecast also have the ordering used below. -/
def Best (R : ℕ) (π : I → ℝ) (A : Finset I) : Prop :=
  A.card = R ∧ ∀ B : Finset I, B.card = R → (∑ i ∈ B, π i ^ 2) ≤ ∑ i ∈ A, π i ^ 2

omit [DecidableEq I] in
theorem exists_best (hR : R ≤ Fintype.card I) (π : I → ℝ) :
    ∃ A, Best R π A := by
  obtain ⟨A,hA,h⟩ := exists_max_image (powersetCard R (univ : Finset I))
    (fun B => ∑ i ∈ B, π i^2) (powersetCard_nonempty.mpr (by simpa using hR))
  exact ⟨A, (mem_powersetCard.mp hA).2,
    fun B hb => h B (mem_powersetCard.mpr ⟨subset_univ _,hb⟩)⟩

omit [Fintype I] in
theorem Best.ranked {A : Finset I} (ha : Best R π A) (hp : ∀ i, 0 < π i) :
    Ranked π A := by
  intro i hi j hj
  have hn : i ∉ A.erase j := fun h => hi (mem_of_mem_erase h)
  have hc : (insert i (A.erase j)).card = R := by
    rw [card_insert_of_notMem hn, card_erase_add_one hj, ha.1]
  have hs := ha.2 _ hc
  rw [sum_insert hn, ← add_sum_erase _ _ hj] at hs
  exact (sq_le_sq₀ (hp i).le (hp j).le).mp (le_of_add_le_add_right hs)

theorem Best.forecast {A : Finset I} (ha : Best R π A) (hπ : ∑ i, π i = 1)
    (B : Finset I) (hb : B.card = R) (ρ : ℝ) :
    IndexEntropy.gap ρ unif (z π A) ≤ IndexEntropy.gap ρ unif (z π B) := by
  rw [IndexEntropy.gap, IndexEntropy.gap, second_z hπ, second_z hπ]
  exact div_le_div_of_nonneg_right
    (mul_le_mul_of_nonneg_left (sub_le_sub_left (ha.2 B hb) _) (sq_nonneg _)) (by norm_num)

/-- Expectation over the retained row. Dropped bits in this expression
are independent padding. All functions below depend only on the posterior. -/
def after (ρ : ℝ) (π : I → ℝ) (A : Finset I) (f : (I → ℝ) → ℝ) :=
  ∑ x, ∑ y, prob ρ π A x y * f (post ρ π A x y)

theorem after_coord (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) (A : Finset I) (i : I) :
    after ρ π A (fun p => p i) = π i := by
  simpa only [after, mul_one, expect, mass_sum] using
    posterior_read hρ hr hp hπ A i (fun _ _ => 1) (by intro _ _ _ _; rfl)

def pairCost (i j : I) (π : I → ℝ) := π i * g (π j / π i)

/-- A concave perspective. Under the posterior update no pair rises in mean. -/
theorem after_pair_le (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) (A : Finset I) (i j : I) :
    after ρ π A (pairCost i j) ≤ pairCost i j π := by
  let t := π j / π i
  let c := g t - slope t * t
  have hs (p : I → ℝ) (h : ∀ i, 0 < p i) :
      pairCost i j p ≤ p i * c + p j * slope t := by
    have hi := h i
    have hu := g_le_tangent (show 0 < t from div_pos (hp j) (hp i)) (div_pos (h j) hi)
    refine (mul_le_mul_of_nonneg_left hu hi.le).trans_eq ?_
    unfold c
    field_simp
    ring
  calc
    _ ≤ after ρ π A (fun p => p i * c + p j * slope t) :=
      sum_le_sum fun x _ => sum_le_sum fun y _ =>
        mul_le_mul_of_nonneg_left (hs _ (post_pos hρ hr hp hπ A x y)) (prob_pos hρ hr hp hπ A x y).le
    _ = after ρ π A (fun p => p i) * c + after ρ π A (fun p => p j) * slope t := by
      simp only [after, mul_add, ← mul_assoc, sum_add_distrib, sum_mul]
    _ = _ := by
      rw [after_coord hρ hr hp hπ, after_coord hρ hr hp hπ]
      have hi := hp i
      unfold pairCost c t
      field_simp
      ring

/-- The exact pair decrease if only the larger posterior coordinate is retained. -/
theorem crossing (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) {A : Finset I} (ha : Ranked π A)
    {i j : I} (hi : i ∉ A) (hj : j ∈ A) :
    π i * h ρ ≤ pairCost i j π - after ρ π A (pairCost i j) := by
  have hei : i ≠ j := by rintro rfl; contradiction
  let t := π j / π i
  let f (b : Bool) := g (t * (1 + ρ * sign b))
  have ht : 1 ≤ t := (one_le_div (hp i)).mpr (ha i hi j hj)
  have eq (x : I → Bool) (y : Bool) :
      pairCost i j (post ρ π A x y) = post ρ π A x y i * f (y == x j) := by
    have hd := D_pos hρ hr hp hπ A x y
    have h0 := hp i
    unfold pairCost f t
    rw [sign_match]
    congr 2
    simp only [post, L, ite_eq_right hi, ite_eq_left hj, mul_one]
    field_simp
  have hf : Reads A (fun x y => f (y == x j)) := by
    intro x x' y hx
    simp only [hx j hj]
  have he : after ρ π A (pairCost i j) =
      π i * ((g (t * (1 + ρ)) + g (t * (1 - ρ))) / 2) := by
    unfold after
    simp_rw [eq, ← mul_assoc]
    rw [posterior_read hρ hr hp hπ A i _ hf]
    have hu := pair ρ i j hei (fun _ => 1) f
    simp only [one_mul, mul_one, Fintype.sum_bool, sign_true, sign_false, f, mul_neg_one,
      ← sub_eq_add_neg] at hu
    rw [hu]
    ring
  rw [he, pairCost, ← mul_sub]
  exact mul_le_mul_of_nonneg_left (pair_gap hρ hr ht) (hp i).le

-- Sum each unordered pair once. The diagonal has value zero.
private def edge (i j : I) (π : I → ℝ) :=
  if i = j then 0 else pairCost i j π

def pool (π : I → ℝ) := (∑ i, ∑ j, edge i j π) / 2

theorem pool_nonneg (hp : ∀ i, 0 < π i) : 0 ≤ pool π := by
  refine div_nonneg (sum_nonneg fun i _ => sum_nonneg fun j _ => ?_) (by norm_num)
  unfold edge pairCost
  split
  · exact le_rfl
  exact mul_nonneg (hp i).le (g_nonneg (div_pos (hp j) (hp i)))

private theorem reversed (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) (A : Finset I) (i j : I) :
    after ρ π A (pairCost i j) = after ρ π A (pairCost j i) := by
  refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
  exact congrArg (prob ρ π A x y * ·)
    (g_ratio_symm (post_pos hρ hr hp hπ A x y i) (post_pos hρ hr hp hπ A x y j))

private def bill (ρ : ℝ) (π : I → ℝ) (A : Finset I) (i j : I) : ℝ :=
  (if i ∈ Aᶜ then π i else 0) * (if j ∈ A then h ρ else 0)

private theorem entry (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) {A : Finset I} (ha : Ranked π A) (i j : I) :
    bill ρ π A i j + bill ρ π A j i ≤ edge i j π - after ρ π A (edge i j) := by
  by_cases he : i = j
  · subst j
    by_cases hi : i ∈ A <;> simp [bill, edge, after, hi]
  have hed : edge i j = pairCost i j := by funext p; simp [edge, he]
  rw [hed]
  by_cases hi : i ∈ A <;> by_cases hj : j ∈ A
  · simpa [bill, hi, hj] using sub_nonneg.mpr (after_pair_le hρ hr hp hπ A i j)
  · have hs : pairCost i j π = pairCost j i π := g_ratio_symm (hp i) (hp j)
    rw [hs, reversed hρ hr hp hπ A i j]
    simpa [bill, hi, hj] using crossing hρ hr hp hπ ha hj hi
  · simpa [bill, hi, hj] using crossing hρ hr hp hπ ha hi hj
  · simpa [bill, hi, hj] using sub_nonneg.mpr (after_pair_le hρ hr hp hπ A i j)

private theorem bill_sum (ρ : ℝ) (hπ : ∑ i, π i = 1) (A : Finset I) :
    (∑ i, ∑ j, bill ρ π A i j) = A.card * h ρ * (1 - W π A) := by
  have hu : (∑ i ∈ Aᶜ, π i) = 1 - W π A := by
    rw [eq_sub_iff_add_eq, W, sum_compl_add_sum, hπ]
  unfold bill
  simp only [← mul_sum, ← sum_mul]
  rw [sum_ite_mem, sum_ite_mem, univ_inter, univ_inter, hu,
    sum_const, nsmul_eq_mul, mul_comm]

private theorem after_sum (ρ : ℝ) (π : I → ℝ) (A : Finset I)
    (f : I → (I → ℝ) → ℝ) :
    (∑ i, after ρ π A (f i)) = after ρ π A (fun p => ∑ i, f i p) := by
  unfold after
  rw [sum_comm]
  refine sum_congr rfl fun x _ => ?_
  rw [sum_comm]
  simp only [mul_sum]

/-- Even at the worst ties, each unit of missing posterior mass is
paid for R times. All non-crossing pairs can only improve the bound. -/
theorem pool_drop (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) {A : Finset I} (ha : Ranked π A) :
    A.card * h ρ * (1 - W π A) ≤ pool π - after ρ π A pool := by
  have hb := sum_le_sum (s := univ) fun i _ =>
    sum_le_sum (s := univ) fun j _ => entry hρ hr hp hπ ha i j
  simp only [sum_add_distrib, sum_sub_distrib] at hb
  have ht : (∑ i, ∑ j, bill ρ π A j i) = ∑ i, ∑ j, bill ρ π A i j := sum_comm
  rw [ht, bill_sum ρ hπ A] at hb
  have hs : (∑ i, ∑ j, after ρ π A (edge i j)) = 2 * after ρ π A pool := by
    simp_rw [after_sum ρ π A (edge _)]
    rw [after_sum]
    simp only [after, pool, mul_sum]
    refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
    simp only [← mul_sum]
    ring
  rw [hs] at hb
  unfold pool at *
  linarith only [hb]

/-- Total price of future predictions, with positive parameters. -/
def budget (ρ : ℝ) (R : ℕ) (π : I → ℝ) :=
  ρ^2 / (2 * IndexEntropy.d ρ) * H π + ρ^2 / (2 * R * h ρ) * pool π

omit [DecidableEq I] in
private theorem entropy_nonneg (hp : ∀ i, 0 < π i) (hπ : ∑ i, π i = 1) :
    0 ≤ H π := by
  unfold H
  refine neg_nonneg.mpr (sum_nonpos fun i _ => ?_)
  have hu : π i ≤ 1 := (single_le_sum (f := π) (fun j _ => (hp j).le) (mem_univ i)).trans_eq hπ
  exact mul_nonpos_of_nonneg_of_nonpos (hp i).le (Real.log_nonpos (hp i).le hu)

theorem budget_nonneg (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) (R : ℕ) : 0 ≤ budget ρ R π := by
  have := IndexEntropy.d_pos hρ hr
  have := h_pos hρ hr
  exact add_nonneg (mul_nonneg (by positivity) (entropy_nonneg hp hπ))
    (mul_nonneg (by positivity) (pool_nonneg hp))

/-- Both sources of loss are charged under the same posterior. -/
theorem one_use (hρ : 0 < ρ) (hr : ρ < 1) (hR : 0 < R)
    (hp : ∀ i, 0 < π i) (hπ : ∑ i, π i = 1)
    {A : Finset I} (ha : Ranked π A) (hc : A.card = R) :
    IndexEntropy.gap ρ unif (z π A) + after ρ π A (budget ρ R) ≤ budget ρ R π := by
  have hx := one_step hρ hr hp hπ A
  have hy := pool_drop hρ hr hp hπ ha
  rw [hc] at hy
  have ht := h_pos hρ hr
  let c := ρ ^ 2 / (2 * R * h ρ)
  have he : c * (R * h ρ * (1 - W π A)) = ρ ^ 2 * (1 - W π A) / 2 := by
    unfold c
    field_simp
  have hu := mul_le_mul_of_nonneg_left hy (show 0 ≤ c by unfold c; positivity)
  rw [he] at hu
  let b := ρ ^ 2 / (2 * IndexEntropy.d ρ)
  have hs : after ρ π A (budget ρ R) = b * after ρ π A H + c * after ρ π A pool := by
    unfold after budget b c
    simp only [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [hs]
  change IndexEntropy.gap ρ unif (z π A) ≤ b * (H π - after ρ π A H) +
      ρ ^ 2 * (1 - W π A) / 2 at hx
  change _ ≤ b * H π + c * pool π
  linarith only [hx, hu]

/-- True-index law. The same index persists. Current pay is evaluated
under its actual label law and the state update sees only retained signs. -/
def actual (ρ : ℝ) (keep : (I → ℝ) → Finset I) (i : I) : ℕ → (I → ℝ) → ℝ
  | 0, _ => 0
  | n+1, p =>
      let A := keep p
      expect ρ i fun x y =>
        loss (ρ * z p A x) y - loss (ρ * sign (x i)) y +
        actual ρ keep i n (post ρ p A x y)

/-- Uniform or nonuniform average of the losses under the true laws. -/
def cumulative (ρ : ℝ) (keep : (I → ℝ) → Finset I) (n : ℕ) (π : I → ℝ) :=
  ∑ i, π i * actual ρ keep i n π

theorem cumulative_step (hρ : 0 < ρ) (hr : ρ < 1) (hp : ∀ i, 0 < π i)
    (hπ : ∑ i, π i = 1) (keep : (I → ℝ) → Finset I) (n : ℕ) :
    cumulative ρ keep (n+1) π =
      IndexEntropy.gap ρ unif (z π (keep π)) + after ρ π (keep π) (cumulative ρ keep n) := by
  let A := keep π
  have he (i : I) : π i * expect ρ i (fun x y => actual ρ keep i n (post ρ π A x y)) =
      after ρ π A (fun p => p i * actual ρ keep i n p) := by
    have reads : Reads A (fun x y => actual ρ keep i n (post ρ π A x y)) := by
      intro x x' y hx
      exact congrArg _ (post_eq ρ π A x x' y hx)
    rw [← posterior_read hρ hr hp hπ A i _ reads]
    simp only [after, mul_assoc]
  have eq (i : I) : π i * actual ρ keep i (n+1) π =
      π i * expect ρ i (fun x y => loss (ρ * z π A x) y - loss (ρ * sign (x i)) y) +
      after ρ π A (fun p => p i * actual ρ keep i n p) := by
    rw [← he, actual]
    simp only [A, expect, mul_add, sum_add_distrib]
  rw [cumulative]
  simp_rw [eq]
  rw [sum_add_distrib, actual_gap ρ hπ, after_sum]
  rfl

theorem sum_le (hρ : 0 < ρ) (hr : ρ < 1) (hR : 0 < R) (keep : (I → ℝ) → Finset I)
    (hk : ∀ p, Best R p (keep p)) (n : ℕ) (hp : ∀ i, 0 < π i) (hπ : ∑ i, π i = 1) :
    cumulative ρ keep n π ≤ budget ρ R π := by
  induction n generalizing π with
  | zero => simpa [cumulative, actual] using budget_nonneg hρ hr hp hπ R
  | succ n ih =>
    rw [cumulative_step hρ hr hp hπ]
    refine le_trans ?_ (one_use hρ hr hR hp hπ ((hk π).ranked hp) (hk π).1)
    refine add_le_add le_rfl (sum_le_sum fun x _ => sum_le_sum fun y _ => ?_)
    exact mul_le_mul_of_nonneg_left
      (ih (post_pos hρ hr hp hπ _ x y) (post_sum hρ hr hp hπ _ x y))
      (prob_pos hρ hr hp hπ _ x y).le

def evenPrior (I : Type*) [Fintype I] (_ : I) := 1 / (Fintype.card I : ℝ)

variable [Nonempty I]

omit [DecidableEq I] in
theorem even_total : ∑ i, evenPrior I i = 1 := by
  simp only [evenPrior, sum_const, card_univ, nsmul_eq_mul]
  field_simp

omit [DecidableEq I] in
theorem even_entropy : H (evenPrior I) = Real.log (Fintype.card I) := by
  unfold H
  have ht : ∀ i, Real.log (evenPrior I i) = -Real.log (Fintype.card I) := by
    intro i
    rw [evenPrior, one_div, Real.log_inv]
  simp_rw [ht]
  rw [← sum_mul, even_total]
  ring

theorem even_pool : pool (evenPrior I) = Fintype.card I - 1 := by
  let N := (Fintype.card I : ℝ)
  have hn : 0 < N := by unfold N; positivity
  have he (i j : I) : edge i j (evenPrior I) =
      2/N - (if i = j then 2/N else 0) := by
    unfold edge pairCost evenPrior
    by_cases h : i = j
    · simp [h]
    rw [ite_eq_right h, ite_eq_right h, div_self (by positivity), g_one]
    unfold N
    ring
  unfold pool
  simp_rw [he, sum_sub_distrib]
  simp only [sum_const, card_univ, nsmul_eq_mul, Fintype.sum_ite_eq]
  unfold N
  field_simp

/-- A single reader works at all horizons. It is optimal for the next
prediction among sets of R coordinates. Its long-run price requires
no factor log N multiplying the memory ratio. -/
theorem all_horizons (hρ : 0 < ρ) (hr : ρ < 1) (hR : 0 < R)
    (hk : R ≤ Fintype.card I) :
    ∃ keep : (I → ℝ) → Finset I, (∀ p, Best R p (keep p)) ∧
      ∀ n, cumulative ρ keep n (evenPrior I) ≤
        Real.log (Fintype.card I) + (36/35) * ((Fintype.card I - 1 : ℝ) / R) := by
  choose keep hall using fun p : I → ℝ => exists_best hk p
  refine ⟨keep, hall, fun n => ?_⟩
  have hn : 1 ≤ (Fintype.card I : ℝ) := by exact_mod_cast (Fintype.card_pos (α := I))
  refine le_trans (sum_le hρ hr hR keep hall n
    (fun i => by unfold evenPrior; positivity) even_total) ?_
  rw [budget, even_pool, even_entropy]
  have hd := IndexEntropy.d_pos hρ hr
  have hx : ρ^2 / (2 * IndexEntropy.d ρ) ≤ 1 := by
    rw [div_le_one (by positivity)]
    linarith only [IndexEntropy.sq_half_le_d (show |ρ| < 1 by rwa [abs_of_pos hρ])]
  refine add_le_add (mul_le_of_le_one_left (Real.log_nonneg hn) hx) ?_
  have ht := mul_le_mul_of_nonneg_right (ratio_le hρ hr)
    (div_nonneg (sub_nonneg.mpr hn) (Nat.cast_nonneg R))
  refine le_trans (le_of_eq ?_) ht
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

end
end EvidenceRanks

#print axioms EvidenceRanks.exists_best
#print axioms EvidenceRanks.Best.ranked
#print axioms EvidenceRanks.Best.forecast
#print axioms EvidenceRanks.after_pair_le
#print axioms EvidenceRanks.crossing
#print axioms EvidenceRanks.pool_drop
#print axioms EvidenceRanks.one_use
#print axioms EvidenceRanks.cumulative_step
#print axioms EvidenceRanks.sum_le
#print axioms EvidenceRanks.even_entropy
#print axioms EvidenceRanks.even_pool
#print axioms EvidenceRanks.all_horizons
