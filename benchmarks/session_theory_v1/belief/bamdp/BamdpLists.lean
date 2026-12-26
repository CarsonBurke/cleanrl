import BamdpOneLine

/-!
# Lists for the tree: enough where every belief shares, and not enough where a hint decides

The agent. Its plans are lists of ways, set beforehand, and then the mean's way. After `m` episodes it takes the list that loses least over its episodes and `m + 1` more by the mean with nothing told in them; it lives the first way, and chooses anew. It keeps no tree: a list doesn't branch on what will be told. The moves are known, with their chances.

**In short.** Two things.
* If the body *shares*, the agent is near the best over a whole life. To share is asked of one belief at a time: some list from there costs no more than `R` times what the best agent will lose, and leaves a small part of what isn't known.
* Not every body shares, though it have but three ways and two hidden numbers. There lists chosen anew lose more than any power of the log of the length, beside an agent that asks once and goes by the answer. There a plan must branch on what is told, or skip ways by the record; to choose anew each episode doesn't make up for it.

**What holds.**
* `as_long_again`: what is left of a list is a list, so from `m` to `2 m` the agent loses at most `3 (1 + e)` times what the least list from there does. `e` is how nearly the least is found, in parts of `m + 1`.
* `by_shares`: if the body shares up to the length `2 ^ n`, with `δ ≤ 1 / (96 (1 + e))`, the agent loses at most `15 (1 + e) R` times the sum, over the lengths `1, 2, 4, … 2 ^ n`, of what the best agent loses in each. So there is no log beyond those in `R` where the best agent's loss grows by a factor with each doubling.
* `near_by_shares`: beside any agent, over any `N` episodes, at most `15 (1 + e) R (log₂ N + 3)` times, if the body shares up to `2 N`. The agent isn't told `N`. `R` is 1 or more, and may hang on the length.
* `shares_of`: it is enough that some list leaves `δ` of what isn't known, its own ways costing `R` times the best agent's loss; or that not knowing costs no more than that.
* `there_is_one`: with finitely many ways there is such an agent for any `e > 0`, if something isn't known at every record and lists lose finitely much. `empty_too`: one that lives by the mean where the empty list is the least is among them, with `e = 1`.

**What fails.** The body `hint`: two hidden numbers, apart, of width 1 about nothing. To stay pays and tells nothing. To go pays their sum less `T`, and tells it. To ask costs `exp (- T)` and tells the first number.
* `never_asks`: from the start, and as long as it has only stayed, the agent of lists doesn't ask (for `e ≤ 1`, within the length `long T`). After the hint a list goes or doesn't, whatever the hint said. If it doesn't, the hint was for nothing, since only going tells the second number. If it does, it could have gone at once.
* `never`: so it goes blind at some time and loses `T`, or stays all its life and loses as much.
* `heeds_loses`: the other asks once, goes once if the first number came out at `T / 4` or more, and then lives by the mean.
* `lists_lose`: `T` or more against `3 exp (- T)` at most, for `T ≥ 64` and any `e ≤ 1`, in a life of one length, `long T`, about `T` over what isn't known at the start, and at most `exp (T ^ 2)`.
* `lists_fail`: so for any `K` and `p` there are such a body (picked after `K` and `p`), a record, a length and an agent of lists that loses more than `K (1 + log N) ^ p` times what the other does. For one body kept fixed the ratio has a bound as `N` grows, by hand. Nothing is left open in it.
* `not_shared`: so for any `K` and `p` one of these bodies doesn't share with `δ = 1 / 192` and `R = K (1 + log N) ^ p`.

**By hand, not proved here.**
* One hidden number, to stay or to go: it should share, with `R` about a log squared. A list has to go about as often as the mean is far off, squared, and each costs the same; the best agent needs only to begin. The log is not slack for the one line in the small model (`waits` in `BamdpOneLineCorners`), and the same is to be expected of lists.
* In `hint` a plan that branches once is enough. So may be a list whose ways can each be skipped by what the record says then.

**What it does not say.**
* Which bodies share, in general. One is shown to in `review/untilwrong/UntilWrongLists.lean` (`parabola_shares`: one hidden number, the best pay a square). For to stay or to go it is by hand only.
* How large a tree is needed in general. The whole tree does (`near_any` in `BamdpOneLine`).
* That the loss is large in all it lives. In `hint` the agent of lists loses `T` where the other loses next to nothing: the ratio has no bound, and the loss itself is no more than about `2 T` (by hand: it stays until that has cost `T`, and then goes). It needs a cheap hint, a small noise, and a life long beside the chance that going pays.
* Anything on moves that aren't known, on planning in drawn or imagined worlds, or on how the best list is found.

Not new in kind: doubling the length, and that plans which don't branch may lose to plans that do. No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace Lists
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone OneLine

/-! ### Lists, and the agent that chooses one anew each episode -/

section Lists
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ)

/-- **What a list loses**: its ways one after the other, whatever they tell, and then `X` episodes by the mean with nothing told in them. -/
noncomputable def plan : List U → ℝ≥0∞ → H → ℝ≥0∞
  | [], X, h => X * cert B M top h
  | u :: l, X, h => lacks B M top h u + next B M (plan l X) h u

/-- The least that a list with something in it loses. -/
noncomputable def listed (X : ℝ≥0∞) (h : H) : ℝ≥0∞ := ⨅ p : U × List U, plan B M top (p.1 :: p.2) X h

/-- **The agent**: after `m` episodes the first way of a list that is the least, with `m + 1` episodes by the mean at its end, or within one part in `(m + 1) / e`. It chooses anew each episode, and isn't told how long it lives. -/
def Lives (e : ℝ≥0) (act : ℕ → H → U) : Prop :=
  ∀ m h, ∃ l, plan B M top (act m h :: l) (m + 1 : ℕ) h ≤ (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * listed B M top (m + 1 : ℕ) h

variable {B M top} {act act' : ℕ → H → U} {e : ℝ≥0} {δ R : ℝ≥0∞}

lemma listed_le (X : ℝ≥0∞) (h : H) (a l) : listed B M top X h ≤ plan B M top (a :: l) X h := iInf_le (fun p : U × List U => plan B M top (p.1 :: p.2) X h) (a, l)

/-- The empty list has no first way. The agent that lives by the mean where the empty list is the least is one of these, with `e = 1`. -/
theorem empty_too (hY : 0 < Y) (ht : Measurable top) {m : ℕ} {h : H} {a : U} (ha : lacks B M top h a = cert B M top h) (hl : ∀ l, plan B M top [] (m + 1 : ℕ) h ≤ plan B M top l (m + 1 : ℕ) h) :
    plan B M top [a] (m + 1 : ℕ) h ≤ (1 + (1 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * listed B M top (m + 1 : ℕ) h := by
  have X0 : ((m + 1 : ℕ) : ℝ≥0∞) ≠ 0 := by simp
  have Xt : ((m + 1 : ℕ) : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
  calc _ ≤ cert B M top h + (m + 1 : ℕ) * cert B M top h := by
        rw [plan, ha]; exact add_le_add le_rfl ((next_mul B M Xt h a).le.trans (mul_le_mul_right (cert_next hY ht h a) _))
    _ = (1 + (1 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * plan B M top [] (m + 1 : ℕ) h := by
        rw [plan, add_mul, one_mul, ENNReal.coe_one, one_mul, ← mul_assoc, ENNReal.inv_mul_cancel X0 Xt, one_mul, add_comm]
    _ ≤ _ := mul_le_mul_right (le_iInf fun p => hl _) _

lemma plan_flat (l X) : Flat M (plan B M top l X) := by
  induction l with
  | nil => exact fun h h' s => by rw [plan, plan, cert_flat h h' s]
  | cons u l ih => exact fun h h' s => congrArg₂ (· + ·) (lacks_flat u h h' s) (next_flat B M ih u h h' s)

lemma plan_meas (ht : Measurable top) (hc : Measurable (cert B M top)) (l X) : Measurable (plan B M top l X) := by
  induction l with
  | nil => exact hc.const_mul _
  | cons u l ih => exact (lacks_meas ht u).add (next_meas B M ih u)

/-- A list would lose no more if it were begun later. -/
lemma plan_next (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) {X : ℝ≥0∞} (hX : X ≠ ⊤) (l) : ∀ h a, next B M (plan B M top l X) h a ≤ plan B M top l X h := by
  induction l with
  | nil => exact fun h a => (next_mul B M hX h a).le.trans (mul_le_mul_right (cert_next hY ht h a) _)
  | cons u l ih =>
    intro h a
    have e : next B M (plan B M top (u :: l) X) h a = next B M (fun h => lacks B M top h u) h a + next B M (fun h => next B M (plan B M top l X) h u) h a := next_add B M (lacks_meas ht u) h a
    rw [e, lacks_next hY ht, next_swap B M hY (plan_meas ht hc l X) (plan_flat l X)]
    exact add_le_add le_rfl (next_mono B M (fun h => ih h a) h u)

lemma plan_mono {X X' : ℝ≥0∞} (hX : X ≤ X') (l) : ∀ h, plan B M top l X h ≤ plan B M top l X' h := by
  induction l with
  | nil => exact fun h => mul_le_mul_left hX _
  | cons u l ih => exact fun h => add_le_add le_rfl (next_mono B M ih h u)

lemma plan_scale {c : ℝ≥0∞} (hc : c ≠ ⊤) (h1 : 1 ≤ c) (X : ℝ≥0∞) (l) : ∀ h, plan B M top l (c * X) h ≤ c * plan B M top l X h := by
  induction l with
  | nil => exact fun h => (mul_assoc _ _ _).le
  | cons u l ih =>
    intro h
    rw [plan, plan, mul_add, ← next_mul B M hc]
    exact add_le_add (le_mul_of_one_le_left' h1) (next_mono B M ih h u)

/-- With leave to be empty. -/
lemma listed_any (hY : 0 < Y) (ht : Measurable top) {X : ℝ≥0∞} (hX : X ≠ ⊤) (l) (h) : listed B M top X h ≤ plan B M top l (X + 1) h := by
  cases l with
  | nil =>
    rw [plan, add_mul, one_mul, add_comm, cert, ENNReal.iInf_add]
    exact le_iInf fun u => (listed_le X h u []).trans (add_le_add le_rfl ((next_mul B M hX h u).le.trans (mul_le_mul_right (cert_next hY ht h u) _)))
  | cons u l => exact (listed_le X h u l).trans (plan_mono le_self_add _ h)

lemma listed_mono {X X' : ℝ≥0∞} (hX : X ≤ X') (h) : listed B M top X h ≤ listed B M top X' h := iInf_mono fun _ => plan_mono hX _ h

lemma listed_next (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) {X : ℝ≥0∞} (hX : X ≠ ⊤) (h a) : next B M (listed B M top X) h a ≤ listed B M top X h :=
  le_iInf fun p => (next_mono B M (fun h => listed_le X h p.1 p.2) h a).trans (plan_next hY ht hc hX _ h a)

/-- **Rolling.** What is left of a list is a list: from any record on the way the agent loses no more than the least lists from there do, for `s + 1` episodes more, and over each length `m` a part in `m` of that for `m`. -/
theorem rolls (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (hW : ∀ X : ℕ, Measurable (listed B M top X)) (hl : Lives B M top e act) (n s h) :
    lost B M top act n s h ≤ listed B M top (s + 1 : ℕ) h + ∑ j ∈ range n, rate 0 e * ((s + j + 1 : ℕ) : ℝ≥0∞)⁻¹ * listed B M top (s + j + 1 : ℕ) h := by
  have ct : ∀ m : ℕ, (rate 0 e : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ ≠ ⊤ := fun m => ENNReal.mul_ne_top ENNReal.coe_ne_top (ENNReal.inv_ne_top.2 (by exact_mod_cast Nat.succ_ne_zero m))
  refine fold hY (T := fun m => listed B M top (m + 1 : ℕ)) (D := fun m h => rate 0 e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * listed B M top (m + 1 : ℕ) h) (fun m => (hW _).const_mul _)
    (fun m h a => (next_mul B M (ct m) h a).le.trans (mul_le_mul_right (listed_next hY ht hc (ENNReal.natCast_ne_top _) h a) _)) (fun m h => ?_) n s h
  obtain ⟨l, hl⟩ := hl m h
  set X : ℝ≥0∞ := ((m + 1 : ℕ) : ℝ≥0∞) with hX
  have X0 : X ≠ 0 := by simp [hX]
  have Xt : X ≠ ⊤ := ENNReal.natCast_ne_top _
  have i1 : X⁻¹ ≤ 1 := ENNReal.inv_le_one.2 (by rw [hX]; exact_mod_cast Nat.succ_le_succ (Nat.zero_le m))
  have c2 : 1 + (2 + (0 : ℕ)) * X⁻¹ ≠ ⊤ := by finiteness
  have h1 : ∀ h', listed B M top (m + 1 + 1 : ℕ) h' ≤ (1 + (2 + (0 : ℕ)) * X⁻¹) * plan B M top l X h' := fun h' => by
    refine (listed_any hY ht (ENNReal.natCast_ne_top _) l h').trans (le_trans (plan_mono (le_of_eq ?_) l h') (plan_scale c2 le_self_add X l h'))
    rw [add_mul, one_mul, mul_assoc, ENNReal.inv_mul_cancel X0 Xt, mul_one, hX]; push_cast; ring
  calc _ ≤ lacks B M top h (act m h) + (1 + (2 + (0 : ℕ)) * X⁻¹) * next B M (plan B M top l X) h (act m h) := add_le_add le_rfl ((next_mono B M h1 h _).trans (next_mul B M c2 h _).le)
    _ ≤ (1 + (2 + (0 : ℕ)) * X⁻¹) * plan B M top (act m h :: l) X h := by rw [plan, mul_add]; exact add_le_add (le_mul_of_one_le_left' le_self_add) le_rfl
    _ ≤ (1 + (2 + (0 : ℕ)) * X⁻¹) * ((1 + e * X⁻¹) * listed B M top X h) := mul_le_mul_right hl _
    _ ≤ (1 + rate 0 e * X⁻¹) * listed B M top X h := by rw [← mul_assoc]; exact mul_le_mul_left (rate_ok 0 e i1) _
    _ = _ := by rw [add_mul, one_mul]

/-- **As long again.** From `m` to `2 m` it loses at most `3 (1 + e)` times what the least list from there does. -/
theorem as_long_again (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (hW : ∀ X : ℕ, Measurable (listed B M top X)) (hl : Lives B M top e act) {m : ℕ} (hm : 0 < m) (h) :
    lost B M top act m m h ≤ 3 * (1 + e) * listed B M top (2 * m : ℕ) h := by
  have h1 : ∀ j ∈ range m, (rate 0 e : ℝ≥0∞) * ((m + j + 1 : ℕ) : ℝ≥0∞)⁻¹ * listed B M top (m + j + 1 : ℕ) h ≤ rate 0 e * (m : ℝ≥0∞)⁻¹ * listed B M top (2 * m : ℕ) h := fun j hj => by
    have := mem_range.1 hj
    refine mul_le_mul' (mul_le_mul_right (ENNReal.inv_le_inv.2 (by exact_mod_cast (by omega : m ≤ m + j + 1))) _) (listed_mono (by exact_mod_cast (by omega : m + j + 1 ≤ 2 * m)) h)
  refine (rolls hY ht hc hW hl m m h).trans ((add_le_add (listed_mono (X' := (2 * m : ℕ)) (Nat.cast_le.2 (by omega)) h) (sum_le_sum h1)).trans (le_of_eq ?_))
  have m0 : (m : ℝ≥0∞) ≠ 0 := by exact_mod_cast hm.ne'
  rw [sum_const, card_range, nsmul_eq_mul, show (m : ℝ≥0∞) * (rate 0 e * (m : ℝ≥0∞)⁻¹ * listed B M top (2 * m : ℕ) h) = (m * (m : ℝ≥0∞)⁻¹) * (rate 0 e * listed B M top (2 * m : ℕ) h) by ring, ENNReal.mul_inv_cancel m0 (ENNReal.natCast_ne_top m), one_mul, OneLine.rate]
  push_cast; ring

/-! ### What is asked of the body, at one belief at a time -/

/-- **Shares.** At every record `h`, for every length `m` up to `S`, some list, the empty one too, loses no more than `R` times what the best agent would lose in `m` episodes from `h`, and `δ` of what living them by the mean would. (`ahead m 0` is what the best agent loses.) `R` may hang on `S`, as a power of its log does. -/
def Shares (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (δ R : ℝ≥0∞) (S : ℕ) : Prop :=
  ∀ m : ℕ, 0 < m → m ≤ S → ∀ h, ∃ l, plan B M top l m h ≤ R * ahead B M top m 0 h + δ * (m * cert B M top h)

/-- What isn't known after a list. -/
noncomputable def left (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) : List U → H → ℝ≥0∞
  | [], h => cert B M top h
  | u :: l, h => next B M (left B M top l) h u

lemma plan_split (ht : Measurable top) (hc : Measurable (cert B M top)) {X : ℝ≥0∞} (hX : X ≠ ⊤) (l) : ∀ h, plan B M top l X h = plan B M top l 0 h + X * left B M top l h := by
  induction l with
  | nil => intro h; rw [plan, plan, left, zero_mul, zero_add]
  | cons u l ih =>
    intro h
    rw [plan, plan, left, add_assoc, ← next_mul B M hX, ← next_add B M (plan_meas ht hc l 0), funext ih]

/-- As it was put: a list that leaves `δ` of what isn't known, and whose own ways lose no more than `R` times what the best agent will; or not knowing costs no more than that. -/
theorem shares_of (ht : Measurable top) (hc : Measurable (cert B M top))
    {S : ℕ} (h : ∀ m : ℕ, 0 < m → m ≤ S → ∀ h, (∃ l, left B M top l h ≤ δ * cert B M top h ∧ plan B M top l 0 h ≤ R * ahead B M top m 0 h) ∨ m * cert B M top h ≤ R * ahead B M top m 0 h) : Shares B M top δ R S := fun m hm hS h' => by
  rcases h m hm hS h' with ⟨l, h1, h2⟩ | h1
  · refine ⟨l, ?_⟩
    rw [plan_split ht hc (ENNReal.natCast_ne_top _), mul_left_comm δ]
    exact add_le_add h2 (mul_le_mul_right h1 _)
  · exact ⟨[], h1.trans le_self_add⟩

lemma listed_shares (hY : 0 < Y) (ht : Measurable top) {S : ℕ} (hS : Shares B M top δ R S) {m : ℕ} (hm : 0 < m) (hmS : m ≤ S) (h) : listed B M top m h ≤ 2 * (R * ahead B M top m 0 h + δ * (m * cert B M top h)) := by
  obtain ⟨l, hl⟩ := hS m hm hmS h
  refine (listed_any hY ht (ENNReal.natCast_ne_top _) l h).trans ((plan_mono ?_ l h).trans ((plan_scale (by norm_num) (by norm_num) _ l h).trans (mul_le_mul_right hl 2)))
  exact_mod_cast (by omega : m + 1 ≤ 2 * m)

/-! ### A life, cut in two -/

/-- The mean of `f` over the records that `n` episodes lead to. -/
noncomputable def along (B : Body k U O L) (M : Mind k H Y) (act : ℕ → H → U) (f : H → ℝ≥0∞) : ℕ → ℕ → H → ℝ≥0∞
  | 0, _, h => f h
  | n + 1, m, h => next B M (along B M act f n (m + 1)) h (act m h)

lemma along_mono {f g : H → ℝ≥0∞} (hf : ∀ h, f h ≤ g h) (n) : ∀ m h, along B M act f n m h ≤ along B M act g n m h := by
  induction n with
  | zero => exact fun _ h => hf h
  | succ n ih => exact fun m h => next_mono B M (ih (m + 1)) h _

lemma along_down {f : H → ℝ≥0∞} (hf : ∀ h a, next B M f h a ≤ f h) (n) : ∀ m h, along B M act f n m h ≤ f h := by
  induction n with
  | zero => exact fun _ _ => le_rfl
  | succ n ih => exact fun m h => (next_mono B M (ih (m + 1)) h _).trans (hf h _)

lemma along_meas (ha : ∀ m, Measurable (act m)) {f : H → ℝ≥0∞} (hf : Measurable f) (n) : ∀ m, Measurable (along B M act f n m) := by
  induction n with
  | zero => exact fun _ => hf
  | succ n ih => exact fun m => next_meas_by (ih (m + 1)) (ha m)

lemma along_add (ha : ∀ m, Measurable (act m)) {f g : H → ℝ≥0∞} (hf : Measurable f) (n) : ∀ m h, along B M act (fun h => f h + g h) n m h = along B M act f n m h + along B M act g n m h := by
  induction n with
  | zero => exact fun _ _ => rfl
  | succ n ih =>
    intro m h
    rw [along, along, along, ← next_add B M (along_meas ha hf n (m + 1)), funext (ih (m + 1))]

lemma along_mul {c : ℝ≥0∞} (hc : c ≠ ⊤) {f : H → ℝ≥0∞} (n) : ∀ m h, along B M act (fun h => c * f h) n m h = c * along B M act f n m h := by
  induction n with
  | zero => exact fun _ _ => rfl
  | succ n ih => intro m h; rw [along, along, ← next_mul B M hc, funext (ih (m + 1))]

lemma lost_cut (ht : Measurable top) (ha : ∀ m, Measurable (act m)) (n n') : ∀ m h, lost B M top act (n + n') m h = lost B M top act n m h + along B M act (lost B M top act n' (m + n)) n m h := by
  induction n with
  | zero => intro m h; rw [Nat.zero_add, lost, zero_add]; rfl
  | succ n ih =>
    intro m h
    rw [show n + 1 + n' = (n + n') + 1 by ring, lost, lost, along, add_assoc, ← next_add B M (lost_meas ht ha n (m + 1)), funext (ih (m + 1)), show m + 1 + n = m + (n + 1) by ring]

lemma rest_cut (n n') : ∀ m h, rest B M top act (n + n') m h = along B M act (rest B M top act n' (m + n)) n m h := by
  induction n with
  | zero => intro m h; rw [Nat.zero_add]; rfl
  | succ n ih => intro m h; rw [show n + 1 + n' = (n + n') + 1 by ring, rest, along, funext (ih (m + 1)), show m + 1 + n = m + (n + 1) by ring]

lemma rest_along (n) : ∀ m h, rest B M top act n m h = along B M act (cert B M top) n m h := by
  induction n with
  | zero => exact fun _ _ => rfl
  | succ n ih => intro m h; rw [rest, along, funext (ih (m + 1))]

/-- A block: what is lost from `m` to `2 m`, in the mean from the start, and what isn't known at its end. -/
lemma block (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (hW : ∀ X : ℕ, Measurable (listed B M top X)) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m))
    (hR : R ≠ ⊤) (hδ : δ ≠ ⊤) (hl : Lives B M top e act) {S : ℕ} (hS : Shares B M top δ R S) {m : ℕ} (hm : 0 < m) (hmS : 2 * m ≤ S) (h : H) :
    m * rest B M top act (2 * m) 0 h ≤ along B M act (lost B M top act m m) m 0 h ∧
      along B M act (lost B M top act m m) m 0 h ≤ 6 * (1 + e) * (R * ahead B M top (2 * m) 0 h + 2 * δ * (m * rest B M top act m 0 h)) := by
  constructor
  · rw [two_mul, rest_cut, Nat.zero_add, ← along_mul (ENNReal.natCast_ne_top _)]
    exact along_mono (fun h => rest_lost hY ht m m h) m 0 h
  have h1 : ∀ h, lost B M top act m m h ≤ 6 * (1 + e) * (R * ahead B M top (2 * m) 0 h + 2 * δ * (m * cert B M top h)) := fun h => by
    refine (as_long_again hY ht hc hW hl hm h).trans ((mul_le_mul_right (listed_shares hY ht hS (by omega : 0 < 2 * m) hmS h) _).trans (le_of_eq ?_))
    push_cast; ring
  have c6 : 6 * (1 + (e : ℝ≥0∞)) ≠ ⊤ := by finiteness
  refine (along_mono h1 m 0 h).trans ?_
  rw [along_mul c6, along_add ha ((hA _).const_mul R), along_mul hR, along_mul (ENNReal.mul_ne_top ENNReal.ofNat_ne_top hδ), along_mul (ENNReal.natCast_ne_top _), rest_along]
  gcongr
  exact along_down (ahead_next hY ht ENNReal.zero_ne_top hA _) m 0 h

/-- Doublings, each with a half of what came before. -/
lemma halves {a x b : ℕ → ℝ≥0∞} (n) (h1 : ∀ i < n, x (i + 1) ≤ 2 * b i) (h2 : ∀ i < n, b i ≤ a i + x i / 8) : ∑ i ∈ range n, b i + x n / 4 ≤ 2 * ∑ i ∈ range n, a i + x 0 / 4 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have ih := ih (fun i hi => h1 i (by omega)) fun i hi => h2 i (by omega)
    have h1 := h1 n (by omega)
    have h2 := h2 n (by omega)
    have q : ∀ y : ℝ≥0∞, y / 4 = y / 8 + y / 8 := fun y => by
      rw [← ENNReal.add_div, ← two_mul, ENNReal.div_eq_inv_mul, ENNReal.div_eq_inv_mul, ← mul_assoc]; congr 1
      rw [show (8 : ℝ≥0∞) = 4 * 2 by norm_num, ENNReal.mul_inv (by norm_num) (by norm_num), mul_assoc, ENNReal.inv_mul_cancel (by norm_num) (by norm_num), mul_one]
    have h3 : x (n + 1) / 4 ≤ b n / 2 := by
      refine (ENNReal.div_le_div_right h1 4).trans (le_of_eq ?_)
      rw [ENNReal.div_eq_inv_mul, ENNReal.div_eq_inv_mul, ← mul_assoc]; congr 1
      rw [show (4 : ℝ≥0∞) = 2 * 2 by norm_num, ENNReal.mul_inv (by norm_num) (by norm_num), mul_assoc, ENNReal.inv_mul_cancel (by norm_num) (by norm_num), mul_one]
    have h4 : b n + b n / 2 ≤ 2 * a n + x n / 4 := by
      calc _ ≤ b n + b n := add_le_add le_rfl ENNReal.half_le_self
        _ ≤ (a n + x n / 8) + (a n + x n / 8) := add_le_add h2 h2
        _ = _ := by rw [q]; ring
    rw [sum_range_succ, sum_range_succ]
    calc _ ≤ ∑ i ∈ range n, b i + (b n + b n / 2) := by rw [add_assoc]; exact add_le_add le_rfl (add_le_add le_rfl h3)
      _ ≤ ∑ i ∈ range n, b i + (2 * a n + x n / 4) := add_le_add le_rfl h4
      _ = (∑ i ∈ range n, b i + x n / 4) + 2 * a n := by ring
      _ ≤ (2 * ∑ i ∈ range n, a i + x 0 / 4) + 2 * a n := add_le_add ih le_rfl
      _ = _ := by ring

/-- **Near the best from one belief at a time.** If the body shares, with `δ` a 96th or less, `2 ^ n` episodes lose at most `15 (1 + e) R` times the sum over the doublings of what the best agent loses in each. So no log where that grows by a factor with each doubling. -/
theorem by_shares (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (hW : ∀ X : ℕ, Measurable (listed B M top X)) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m))
    (hR : R ≠ ⊤) (h1R : 1 ≤ R) (hδ : 96 * (1 + e) * δ ≤ 1) (hl : Lives B M top e act) (n : ℕ) (hS : Shares B M top δ R (2 ^ n)) (h : H) :
    lost B M top act (2 ^ n) 0 h ≤ 15 * (1 + e) * R * ∑ i ∈ range (n + 1), ahead B M top (2 ^ i) 0 h := by
  have dt : δ ≠ ⊤ := by rintro rfl; rw [ENNReal.mul_top (by simp)] at hδ; exact absurd hδ (by simp)
  set b : ℕ → ℝ≥0∞ := fun i => along B M act (lost B M top act (2 ^ i) (2 ^ i)) (2 ^ i) 0 h with hb
  set x : ℕ → ℝ≥0∞ := fun i => (2 ^ i : ℕ) * rest B M top act (2 ^ i) 0 h with hx
  have B0 := fun i (hi : i < n) => block (B := B) (M := M) hY ht hc hW hA ha hR dt hl hS (pow_pos two_pos i) (by rw [← pow_succ']; exact Nat.pow_le_pow_right two_pos hi) h
  have h1 : ∀ i < n, x (i + 1) ≤ 2 * b i := fun i hi => by
    refine le_trans (le_of_eq ?_) (mul_le_mul_right (B0 i hi).1 2)
    simp only [hx]; rw [show 2 ^ (i + 1) = 2 * 2 ^ i by ring]; push_cast; ring
  have h2 : ∀ i < n, b i ≤ 6 * (1 + e) * R * ahead B M top (2 ^ (i + 1)) 0 h + x i / 8 := fun i hi => by
    refine (B0 i hi).2.trans ?_
    rw [mul_add, ← mul_assoc _ R, show 2 * 2 ^ i = 2 ^ (i + 1) by ring]
    refine add_le_add le_rfl ?_
    rw [ENNReal.le_div_iff_mul_le (Or.inl (by norm_num)) (Or.inl (by norm_num))]
    calc _ = (96 * (1 + e) * δ) * x i := by simp only [hx]; ring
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
  have h4 : lost B M top act 1 0 h ≤ 2 * (1 + e) * cert B M top h := by
    obtain ⟨l, hl⟩ := hl 0 h
    have e2 : lost B M top act 1 0 h = lacks B M top h (act 0 h) := by
      rw [lost]; have : lost B M top act 0 (0 + 1) = fun _ => 0 := rfl
      rw [this, next_const B M hY, add_zero]
    have h5 := listed_any (B := B) (M := M) hY ht (X := (0 + 1 : ℕ)) (ENNReal.natCast_ne_top _) [] h
    rw [e2]
    refine le_self_add.trans (hl.trans ((mul_le_mul_right h5 _).trans (le_of_eq ?_)))
    rw [plan]; push_cast; rw [inv_one]; ring
  have h5 : x 0 / 4 ≤ cert B M top h := by
    refine le_trans ?_ (rest_le (act := act) (B := B) (M := M) hY ht (2 ^ 0) 0 h)
    simp only [hx, pow_zero, Nat.cast_one, one_mul]
    exact ENNReal.div_le_of_le_mul (le_mul_of_one_le_right' (by norm_num))
  have h6 := le_self_add.trans (halves n h1 h2)
  rw [h3, sum_range_succ', e1]
  calc _ ≤ 2 * (1 + e) * cert B M top h + (2 * ∑ i ∈ range n, 6 * (1 + e) * R * ahead B M top (2 ^ (i + 1)) 0 h + cert B M top h) := add_le_add h4 (h6.trans (add_le_add le_rfl h5))
    _ = 12 * (1 + e) * R * ∑ i ∈ range n, ahead B M top (2 ^ (i + 1)) 0 h + (2 * (1 + e) + 1) * cert B M top h := by rw [← mul_sum]; ring
    _ ≤ 15 * (1 + e) * R * ∑ i ∈ range n, ahead B M top (2 ^ (i + 1)) 0 h + 15 * (1 + e) * R * cert B M top h := by
        have : 2 * (1 + (e : ℝ≥0∞)) + 1 ≤ 15 * (1 + e) * R := by
          calc _ ≤ 2 * (1 + (e : ℝ≥0∞)) + 1 * (1 + e) := by gcongr; rw [one_mul]; exact le_self_add
            _ = 3 * (1 + e) * 1 := by ring
            _ ≤ _ := by gcongr; norm_num
        gcongr; norm_num
    _ = _ := by ring

/-- Twice the length costs the best agent at most twice as much. -/
lemma ahead_double (hY : 0 < Y) (ht : Measurable top) (hA : ∀ d, Measurable (ahead B M top d 0)) (n n' : ℕ) : ∀ h, ahead B M top (n + n') 0 h ≤ ahead B M top n 0 h + ahead B M top n' 0 h := by
  induction n with
  | zero => intro h; rw [Nat.zero_add]; exact le_add_self
  | succ n ih =>
    intro h
    rw [show n + 1 + n' = (n + n') + 1 by ring, ahead_succ, ahead_succ, ENNReal.iInf_add]
    refine iInf_mono fun u => ?_
    rw [line, line, add_assoc]
    refine add_le_add le_rfl ((next_mono B M ih h u).trans ?_)
    rw [next_add B M (hA n)]
    exact add_le_add le_rfl (ahead_next hY ht ENNReal.zero_ne_top hA n' h u)

/-- **Beside any agent**, for any number of episodes. -/
theorem near_by_shares (hY : 0 < Y) (ht : Measurable top) (hc : Measurable (cert B M top)) (hW : ∀ X : ℕ, Measurable (listed B M top X)) (hA : ∀ d, Measurable (ahead B M top d 0)) (ha : ∀ m, Measurable (act m))
    (hR : R ≠ ⊤) (h1R : 1 ≤ R) (hδ : 96 * (1 + e) * δ ≤ 1) (hl : Lives B M top e act) {N : ℕ} (hN : 0 < N) (hS : Shares B M top δ R (2 * N)) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ 15 * (1 + e) * R * (Nat.log 2 N + 3 : ℕ) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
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
  refine (lost_mono' n2 0 h).trans ((by_shares hY ht hc hW hA ha hR h1R hδ hl (n + 1) (fun m hm hS' => hS m hm (hS'.trans (by rw [pow_succ']; omega))) h).trans ?_)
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

lemma listed_meas [Countable U] (ht : Measurable top) (X : ℝ≥0∞) : Measurable (listed B M top X) := Measurable.iInf fun _ => plan_meas ht (cert_meas_of ht) _ _
end Lists

/-! ### Tools: what an answer does to a width, and the mean of an exponential -/

section Tilt
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}

lemma step_vec (v : ℝ) (z : k → ℝ) (P : Matrix k k ℝ) (x : k → ℝ) : Belief.stepP v z P *ᵥ x = P *ᵥ x - (z ⬝ᵥ P *ᵥ x) • Belief.gain v P z := by
  have e0 : vecMulVec (Belief.gain v P z) (0 : k → ℝ) = 0 := by ext; simp [vecMulVec_apply]
  rw [Belief.stepP, Belief.kda, e0, add_zero, ← mulVec_mulVec, sub_mulVec, one_mulVec, vecMulVec_mulVec]
  ext i; simp [mul_comm]

lemma sym_form {P : Matrix k k ℝ} (hP : P.PosDef) (x z : k → ℝ) : x ⬝ᵥ P *ᵥ z = z ⬝ᵥ P *ᵥ x := by
  have h : Pᵀ = P := by simpa using hP.isHermitian.eq
  rw [dotProduct_mulVec, ← mulVec_transpose, h, dotProduct_comm]

lemma step_form {v : ℝ} {P : Matrix k k ℝ} (hP : P.PosDef) (z x : k → ℝ) : x ⬝ᵥ Belief.stepP v z P *ᵥ x = x ⬝ᵥ P *ᵥ x - (z ⬝ᵥ P *ᵥ x) ^ 2 / (v + z ⬝ᵥ P *ᵥ z) := by
  rw [step_vec, dotProduct_sub, dotProduct_smul, Belief.gain, dotProduct_smul, sym_form hP x z, Belief.spread]
  simp only [smul_eq_mul]; ring

variable (M : Mind k H Y)

lemma form_down (hY : 0 < Y) (h : H) (z y) (x : k → ℝ) : x ⬝ᵥ M.C (M.nx h z y) *ᵥ x ≤ x ⬝ᵥ M.C h *ᵥ x := by
  have := form_nonneg (M.pos h) z
  rw [M.C_nx, step_form (M.pos h)]
  have : 0 ≤ (z ⬝ᵥ M.C h *ᵥ x) ^ 2 / (Y ^ 2 + z ⬝ᵥ M.C h *ᵥ z) := by positivity
  linarith

/-- An act tells its own key to within its noise. -/
lemma form_told (hY : 0 < Y) (h : H) (x : k → ℝ) (y) : x ⬝ᵥ M.C (M.nx h x y) *ᵥ x ≤ Y ^ 2 := by
  have h0 := form_nonneg (M.pos h) x
  have Y2 : 0 < Y ^ 2 := by positivity
  rw [M.C_nx, step_form (M.pos h)]
  generalize x ⬝ᵥ M.C h *ᵥ x = s at h0 ⊢
  generalize Y ^ 2 = v at Y2 ⊢
  have p : 0 < v + s := by linarith
  have e : v - (s - s ^ 2 / (v + s)) = v ^ 2 / (v + s) := by field_simp; ring
  have : 0 ≤ v ^ 2 / (v + s) := by positivity
  linarith

/-- The mean of `exp (x · w)` by what is believed. -/
noncomputable def tilt (x : k → ℝ) (h : H) : ℝ≥0∞ := mean M (fun w _ => ENNReal.ofReal (Real.exp (x ⬝ᵥ w))) h

lemma tilt_is (x : k → ℝ) (h : H) : tilt M x h = ENNReal.ofReal (Real.exp (x ⬝ᵥ M.mean h + x ⬝ᵥ M.C h *ᵥ x / 2)) := by
  have e : ∀ w, M.bel h w * ENNReal.ofReal (Real.exp (x ⬝ᵥ w)) = ENNReal.ofReal (Belief.normalVec (M.C h) (M.mean h + M.C h *ᵥ x) w) * ENNReal.ofReal (Real.exp (x ⬝ᵥ M.mean h + x ⬝ᵥ M.C h *ᵥ x / 2)) := fun w => by
    rw [Mind.bel, ← ENNReal.ofReal_mul (normalVec_nonneg _ _ _), ← ENNReal.ofReal_mul (normalVec_nonneg _ _ _)]
    refine congrArg ENNReal.ofReal ?_
    rw [Belief.normalVec, Belief.normalVec, mul_assoc, mul_assoc, ← Real.exp_add, ← Real.exp_add]
    refine congrArg _ (congrArg Real.exp ?_)
    rw [Belief.energy, Belief.energy, show w - (M.mean h + M.C h *ᵥ x) = (w - M.mean h) - M.C h *ᵥ x by abel]
    obtain ⟨u, hu⟩ : ∃ u, u = w - M.mean h := ⟨_, rfl⟩
    rw [← hu]
    have e1 : (M.C h)⁻¹ *ᵥ (M.C h *ᵥ x) = x := (undo (M.pos h) x).2
    have e2 : (M.C h *ᵥ x) ⬝ᵥ (M.C h)⁻¹ *ᵥ u = x ⬝ᵥ u := by rw [sym_form (M.pos h).inv, e1, dotProduct_comm]
    have e3 : x ⬝ᵥ w = x ⬝ᵥ u + x ⬝ᵥ M.mean h := by rw [hu, dotProduct_sub]; ring
    rw [mulVec_sub, e1, sub_dotProduct, dotProduct_sub, dotProduct_sub, e2, e3, dotProduct_comm u x, dotProduct_comm (M.C h *ᵥ x) x]; ring
  obtain ⟨h1, h2⟩ := Belief.normalVec_integral (M.pos h) (M.mean h + M.C h *ᵥ x)
  rw [tilt, mean]; simp only [e]
  rw [lintegral_mul_const _ (normalVec_cont _ _).measurable.ennreal_ofReal, ← ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall fun _ => normalVec_nonneg _ _ _), h2, ENNReal.ofReal_one, one_mul]

lemma tilt_cont (x : k → ℝ) : Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (Real.exp (x ⬝ᵥ p.1)) := (Real.measurable_exp.comp (meas_dot measurable_const measurable_fst)).ennreal_ofReal

lemma tilt_meas (x : k → ℝ) : Measurable (tilt M x) := mean_meas M (tilt_cont x)

lemma tilt_next (B : Body k U O L) (hY : 0 < Y) (x : k → ℝ) (h u) : next B M (tilt M x) h u = tilt M x h := by
  change next B M (mean M _) h u = _
  rw [next_mean B M hY (tilt_cont x), after]
  simp only [tell_world hY]
  rw [← sum_mul, chances, one_mul]; rfl
end Tilt

/-! ### The body with a hint -/

/-- Three ways. -/
inductive Way | stay | go | ask
deriving DecidableEq, Fintype

instance : MeasurableSpace Way := ⊤
instance : DiscreteMeasurableSpace Way := ⟨fun _ => trivial⟩
instance : Nonempty Way := ⟨.stay⟩

/-- What going tells: the sum of the two hidden numbers. -/
def both : Bool → ℝ := fun _ => 1
/-- What the hint is of: the first of them. -/
def first : Bool → ℝ := fun i => if i then 1 else 0
/-- The second. -/
def second : Bool → ℝ := fun i => if i then 0 else 1

def hintKey : ℕ → Way → Bool → ℝ
  | 0, .go => both
  | 0, .ask => first
  | 1, .ask => -first
  | _, _ => 0

/-- **The hint.** Two hidden numbers. To stay pays and tells nothing. To go pays their sum less `T`, and tells it. To ask costs `c` and tells the first number (its two acts have the key and its opposite, so its pay is known). -/
noncomputable def hint (T c : ℝ) : Body Bool Way Unit 2 where
  p _ _ := 1
  key l u _ := hintKey l u
  fare u := match u with | .stay => 0 | .go => T | .ask => c
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey _ _ := .of_discrete
  mfare := .of_discrete

/-- The best pay. -/
def goes (T : ℝ) (w : Bool → ℝ) : ℝ := max 0 (both ⬝ᵥ w - T)

variable {H : Type*} [MeasurableSpace H] {Y T c : ℝ}

lemma goes_meas : Measurable (goes T) := measurable_const.max ((meas_dot measurable_const measurable_id).sub_const _)

lemma hint_pay (w : Bool → ℝ) (u) : (hint T c).pay w u = match u with | .stay => 0 | .go => both ⬝ᵥ w - T | .ask => -c := by
  cases u <;> simp [Body.pay, Body.keys, hint, hintKey, sum_range_succ]

lemma hint_up (hc : 0 ≤ c) (w : Bool → ℝ) (u) : (hint T c).pay w u ≤ goes T w := by
  rw [hint_pay, goes]
  cases u
  exacts [le_max_left _ _, le_max_right _ _, (neg_nonpos.2 hc).trans (le_max_left _ _)]

/-- The mean's own way. -/
noncomputable def own (M : Mind Bool H Y) (T : ℝ) (h : H) : Way := if 0 < both ⬝ᵥ M.mean h - T then .go else .stay

variable {M : Mind Bool H Y}

lemma own_pay (h : H) : (hint T c).pay (M.mean h) (own M T h) = goes T (M.mean h) := by
  rw [own, goes]; split_ifs with k
  · rw [hint_pay]; exact (max_eq_right k.le).symm
  · rw [hint_pay]; exact (max_eq_left (not_lt.1 k)).symm

lemma hint_best (m : Bool → ℝ) : ∃ u, (hint T c).pay m u = goes T m := by
  rcases le_total (both ⬝ᵥ m - T) 0 with h | h
  · exact ⟨.stay, by rw [hint_pay, goes, max_eq_left h]⟩
  · exact ⟨.go, by rw [hint_pay, goes, max_eq_right h]⟩

lemma hint_lacks (hY : 0 < Y) (hc : 0 ≤ c) (h : H) (u) : lacks (hint T c) M (goes T) h u = cert (hint T c) M (goes T) h + ENNReal.ofReal (goes T (M.mean h) - (hint T c).pay (M.mean h) u) :=
  lacks_is hY (hint_up hc) hint_best goes_meas h u

lemma own_lacks (hY : 0 < Y) (hc : 0 ≤ c) (h : H) : lacks (hint T c) M (goes T) h (own M T h) = cert (hint T c) M (goes T) h := by
  rw [hint_lacks hY hc, own_pay]; simp

lemma ask_lacks (hc : 0 ≤ c) (h : H) : lacks (hint T c) M (goes T) h .ask = lacks (hint T c) M (goes T) h .stay + ENNReal.ofReal c := by
  have m1 : Measurable fun w => M.bel h w * ENNReal.ofReal (goes T w) := (M.bel_meas h).mul goes_meas.ennreal_ofReal
  simp only [lacks, hint_pay, sub_zero, sub_neg_eq_add]
  simp only [fun w => ENNReal.ofReal_add (p := goes T w) (le_max_left _ _) hc, mul_add]
  rw [lintegral_add_left m1, bel_const]

lemma stay_own (h : H) : lacks (hint T c) M (goes T) h .stay = mean M (fun w _ => ENNReal.ofReal (goes T w)) h := by simp only [lacks, hint_pay, sub_zero, mean]

lemma cert_stay (h : H) : cert (hint T c) M (goes T) h ≤ lacks (hint T c) M (goes T) h .stay := iInf_le _ _

/-- What going may bring is less than an exponential. -/
lemma goes_exp {a : ℝ} (ha : 1 ≤ a) (w : Bool → ℝ) : goes T w ≤ Real.exp ((a • both) ⬝ᵥ w) * Real.exp (-(a * T)) := by
  rw [← Real.exp_add, smul_dotProduct, smul_eq_mul, goes]
  have := Real.add_one_le_exp (a * (both ⬝ᵥ w) + -(a * T))
  refine max_le (Real.exp_pos _).le ?_
  rcases le_total (both ⬝ᵥ w - T) 0 with h | h
  · exact h.trans (Real.exp_pos _).le
  · nlinarith

lemma stay_tilt {a : ℝ} (ha : 1 ≤ a) (h : H) : lacks (hint T c) M (goes T) h .stay ≤ tilt M (a • both) h * ENNReal.ofReal (Real.exp (-(a * T))) := by
  have m1 : Measurable fun w : Bool → ℝ => M.bel h w * ENNReal.ofReal (Real.exp ((a • both) ⬝ᵥ w)) := (M.bel_meas h).mul (Real.measurable_exp.comp (meas_dot measurable_const measurable_id)).ennreal_ofReal
  rw [stay_own, tilt, mean, mean, ← lintegral_mul_const _ m1]
  refine lintegral_mono fun w => ?_
  rw [mul_assoc, ← ENNReal.ofReal_mul (Real.exp_pos _).le]
  exact mul_le_mul_right (ENNReal.ofReal_le_ofReal (goes_exp ha w)) _

/-- Where the sum is known to within `s`, the mean's own way loses no more than `s`. -/
lemma cert_known (hY : 0 < Y) (hc : 0 ≤ c) (h : H) {s : ℝ} (hs : 0 < s) (hC : both ⬝ᵥ M.C h *ᵥ both ≤ s ^ 2) : cert (hint T c) M (goes T) h ≤ ENNReal.ofReal s := by
  rw [← own_lacks hY hc]
  have h1 := M.squares hY h (ι := Unit) (f := fun w => goes T w - (hint T c).pay w (own M T h)) 0 (fun _ => both) (a := s / 2) (r := 1 / (2 * s)) (by positivity) (by positivity) (fun w => sub_nonneg.2 (hint_up hc w _)) fun w => by
    rw [zero_dotProduct, add_zero, Fintype.sum_unique, dotProduct_sub]
    set x := both ⬝ᵥ w
    set m := both ⬝ᵥ M.mean h with hm
    have h2 : |x - m| ≤ s / 2 + 1 / (2 * s) * (x - m) ^ 2 := by
      have : s / 2 + 1 / (2 * s) * (x - m) ^ 2 - |x - m| = (s - |x - m|) ^ 2 / (2 * s) := by rw [← sq_abs (x - m)]; field_simp; ring
      have : 0 ≤ (s - |x - m|) ^ 2 / (2 * s) := by positivity
      linarith
    refine le_trans ?_ h2
    have a1 := le_abs_self (x - m); have a2 := neg_abs_le (x - m); have a3 := abs_nonneg (x - m)
    rw [own, goes, ← hm]; split_ifs with k <;> rw [hint_pay] <;> rcases le_total 0 (x - T) with j | j
    · rw [max_eq_right j]; linarith
    · rw [max_eq_left j]; change 0 - (x - T) ≤ _; linarith
    · rw [max_eq_right j]; linarith
    · rw [max_eq_left j]; linarith
  refine h1.trans (ENNReal.ofReal_le_ofReal ?_)
  rw [Fintype.sum_unique]
  have : 1 / (2 * s) * (both ⬝ᵥ M.C h *ᵥ both) ≤ 1 / (2 * s) * s ^ 2 := by gcongr
  have : 1 / (2 * s) * s ^ 2 = s / 2 := by field_simp
  linarith

/-- The second number is as it was at the start. -/
def Apart (M : Mind Bool H Y) (h : H) : Prop := M.C h *ᵥ second = second ∧ M.mean h ⬝ᵥ second = 0

lemma Apart.nx {h : H} (s : Apart M h) {z : Bool → ℝ} (hz : z ⬝ᵥ second = 0) (y) : Apart M (M.nx h z y) := by
  constructor
  · rw [M.C_nx, step_vec, s.1, hz, zero_smul, sub_zero]
  · rw [M.mean_nx, add_dotProduct, s.2, smul_dotProduct, Belief.gain, smul_dotProduct, dotProduct_comm (M.C h *ᵥ z), sym_form (M.pos h), s.1, hz]; simp

lemma key_apart {u : Way} (hu : u ≠ .go) (l) : (hint T c).key l u () ⬝ᵥ second = 0 := by
  cases u
  · simp [hint, hintKey]
  · exact absurd rfl hu
  · match l with
    | 0 => simp [hint, hintKey, first, second, dotProduct]
    | 1 => simp [hint, hintKey, first, second, dotProduct]
    | l + 2 => simp [hint, hintKey]

lemma apart_goes {u : Way} (hu : u ≠ .go) (l) : ∀ h h', Goes (hint T c) M u () l h h' → Apart M h → Apart M h' := by
  induction l with
  | zero => rintro h _ rfl s; exact s
  | succ l ih => rintro h h' ⟨y, hy⟩ s; exact ih _ _ hy (s.nx (key_apart hu l) y)

lemma form_goes (hY : 0 < Y) (x : Bool → ℝ) (u : Way) (l) : ∀ h h', Goes (hint T c) M u () l h h' → x ⬝ᵥ M.C h' *ᵥ x ≤ x ⬝ᵥ M.C h *ᵥ x := by
  induction l with
  | zero => rintro h _ rfl; exact le_rfl
  | succ l ih => rintro h h' ⟨y, hy⟩; exact (ih _ _ hy).trans (form_down M hY _ _ _ _)

lemma go_tells (hY : 0 < Y) {h h' : H} (g : Goes (hint T c) M .go () 2 h h') : both ⬝ᵥ M.C h' *ᵥ both ≤ Y ^ 2 := by
  obtain ⟨y, y', rfl⟩ := g
  exact form_told M hY _ _ _

lemma ask_tells (hY : 0 < Y) {h h' : H} (g : Goes (hint T c) M .ask () 2 h h') : first ⬝ᵥ M.C h' *ᵥ first ≤ Y ^ 2 := by
  obtain ⟨y, y', rfl⟩ := g
  exact form_told M hY _ _ _

lemma stay_tells {h h' : H} (g : Goes (hint T c) M .stay () 2 h h') : Same M h h' := by
  obtain ⟨y, y', rfl⟩ := g
  have e : ∀ h y, Same M h (M.nx h 0 y) := fun h y => ⟨by rw [M.C_nx, Belief.stepP, Belief.kda, Belief.gain]; simp, by rw [M.mean_nx, Belief.gain]; simp⟩
  exact ⟨(e h y).1.trans (e _ y').1, (e h y).2.trans (e _ y').2⟩

/-- The sum of a form, while the second number is apart. -/
lemma apart_form {h : H} (s : Apart M h) (a b : ℝ) : (a • first + b • second) ⬝ᵥ M.C h *ᵥ (a • first + b • second) = a ^ 2 * (first ⬝ᵥ M.C h *ᵥ first) + b ^ 2 := by
  have e1 : second ⬝ᵥ second = 1 := by simp [second, dotProduct]
  have e2 : first ⬝ᵥ second = 0 := by simp [first, second, dotProduct]
  have e3 : second ⬝ᵥ M.C h *ᵥ first = 0 := by rw [sym_form (M.pos h), s.1, e2]
  simp only [mulVec_add, mulVec_smul, s.1, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, e1, e2, e3]; ring

lemma both_is (a : ℝ) : a • both = a • first + a • second := by ext i; cases i <;> simp [both, first, second]

lemma apart_mean {h : H} (s : Apart M h) (a : ℝ) : (a • both) ⬝ᵥ M.mean h = a * (first ⬝ᵥ M.mean h) := by
  rw [both_is, add_dotProduct, smul_dotProduct, smul_dotProduct, dotProduct_comm second, s.2]; simp

/-! ### The agent of lists never asks -/

section Agent
variable {H : Type*} [MeasurableSpace H] {Y T c : ℝ} {M : Mind Bool H Y}

/-- What the first number alone could bring over `T`, and a little more. -/
noncomputable def alone (M : Mind Bool H Y) (T : ℝ) (h : H) : ℝ≥0∞ := tilt M (T • first) h * ENNReal.ofReal (Real.exp (-(T * T)))

lemma alone_meas : Measurable (alone M T) := (tilt_meas M _).mul_const _

lemma alone_next (hY : 0 < Y) (h u) : next (hint T c) M (alone M T) h u = alone M T h := by
  have e : alone M T = fun h => ENNReal.ofReal (Real.exp (-(T * T))) * tilt M (T • first) h := funext fun h => mul_comm _ _
  rw [e, next_mul _ M ENNReal.ofReal_ne_top, tilt_next M _ hY]

/-- While the second number is apart, an episode by the mean loses nearly what staying does. -/
lemma stay_near (hY : 0 < Y) (hc : 0 ≤ c) (hT : 1 ≤ T) {h : H} (s : Apart M h) : lacks (hint T c) M (goes T) h .stay ≤ cert (hint T c) M (goes T) h + alone M T h := by
  rw [hint_lacks hY hc]
  refine add_le_add le_rfl ?_
  rw [alone, tilt_is, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
  refine ENNReal.ofReal_le_ofReal ?_
  have e := apart_mean s 1
  rw [one_smul, one_mul] at e
  have f0 := form_nonneg (M.pos h) (T • first)
  rw [hint_pay, goes, e, sub_zero, smul_dotProduct, smul_eq_mul]
  set m := first ⬝ᵥ M.mean h
  have h1 := Real.add_one_le_exp (T * m + (T • first) ⬝ᵥ M.C h *ᵥ (T • first) / 2 + -(T * T))
  refine max_le (Real.exp_pos _).le ?_
  rcases le_total (m - T) 0 with k | k
  · exact k.trans (Real.exp_pos _).le
  · nlinarith

/-- **A list with no going in it brings next to nothing**: only going tells the second number. -/
lemma no_go (hY : 0 < Y) (hc : 0 ≤ c) (hT : 1 ≤ T) {X : ℝ≥0∞} (hX : X ≠ ⊤) (l : List Way) (hl : ∀ u ∈ l, u ≠ .go) : ∀ h, Apart M h →
    X * lacks (hint T c) M (goes T) h .stay ≤ plan (hint T c) M (goes T) l X h + X * alone M T h := by
  induction l with
  | nil => intro h s; rw [plan, ← mul_add]; exact mul_le_mul_right (stay_near hY hc hT s) _
  | cons u l ih =>
    intro h s
    have hc' := cert_meas_of (B := hint T c) (M := M) (goes_meas (T := T))
    have hu := hl u (List.mem_cons_self ..)
    calc _ = next (hint T c) M (fun h => X * lacks (hint T c) M (goes T) h .stay) h u := by rw [next_mul _ M hX, lacks_next hY goes_meas]
      _ ≤ next (hint T c) M (fun h => plan (hint T c) M (goes T) l X h + X * alone M T h) h u := next_goes _ M fun o h' g => ih (fun u hu => hl u (List.mem_cons_of_mem _ hu)) h' (apart_goes hu _ _ _ g s)
      _ = next (hint T c) M (plan (hint T c) M (goes T) l X) h u + X * alone M T h := by rw [next_add _ M (plan_meas goes_meas hc' l X), next_mul _ M hX, alone_next hY]
      _ ≤ _ := by rw [plan, add_assoc]; exact le_add_self

/-- A list with a way in it pays for that way. -/
lemma pays {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ} {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} (hY : 0 < Y) (ht : Measurable top) {X : ℝ≥0∞} {u : U} (l : List U) (hl : u ∈ l) :
    ∀ h, lacks B M top h u ≤ plan B M top l X h := by
  induction l with
  | nil => simp at hl
  | cons a l ih =>
    intro h
    rcases List.mem_cons.1 hl with rfl | k
    · rw [plan]; exact le_self_add
    · rw [plan, ← lacks_next hY ht h u a]; exact (next_mono B M (ih k) h a).trans le_add_self

/-- The record it starts from: two numbers apart, of width 1, about nothing. -/
def Shy (M : Mind Bool H Y) (h : H) : Prop := M.C h = 1 ∧ M.mean h = 0

/-- What isn't known there. -/
noncomputable def hoped (T : ℝ) : ℝ≥0∞ := ∫⁻ w : Bool → ℝ, ENNReal.ofReal (Belief.normalVec 1 0 w) * ENNReal.ofReal (goes T w)

lemma Shy.apart {h : H} (s : Shy M h) : Apart M h := ⟨by rw [s.1, one_mulVec], by rw [s.2, zero_dotProduct]⟩

lemma shy_stay {h : H} (s : Shy M h) : lacks (hint T c) M (goes T) h .stay = hoped T := by
  simp only [stay_own, mean, Mind.bel, s.1, s.2, hoped]

lemma shy_cert (hY : 0 < Y) (hc : 0 ≤ c) (hT : 0 ≤ T) {h : H} (s : Shy M h) : cert (hint T c) M (goes T) h = hoped T := by
  have := hint_lacks (T := T) (c := c) (M := M) hY hc h .stay
  rw [shy_stay s, s.2] at this
  simpa [goes, hint_pay, hT] using this.symm

lemma shy_go (hY : 0 < Y) (hc : 0 ≤ c) (hT : 0 ≤ T) {h : H} (s : Shy M h) : lacks (hint T c) M (goes T) h .go = hoped T + ENNReal.ofReal T := by
  rw [hint_lacks hY hc, shy_cert hY hc hT s, s.2]
  simp [goes, hint_pay, hT]

lemma shy_alone {h : H} (s : Shy M h) : alone M T h = ENNReal.ofReal (Real.exp (-(T ^ 2 / 2))) := by
  have e : first ⬝ᵥ first = 1 := by simp [first, dotProduct]
  rw [alone, tilt_is, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add, s.1, s.2, one_mulVec, smul_dotProduct, smul_dotProduct, dotProduct_smul, e]
  refine congrArg ENNReal.ofReal (congrArg Real.exp ?_)
  simp only [dotProduct_zero, smul_eq_mul]; ring

/-- **So it doesn't ask.** After the hint a list goes, or doesn't, whatever the hint said. If it doesn't, the hint was for nothing. If it does, it could have gone without. -/
lemma never_asks (hY : 0 < Y) (hc : 0 ≤ c) (hT : 1 ≤ T) {e : ℝ≥0} (he : e ≤ 1) {act : ℕ → H → Way} (hl : Lives (hint T c) M (goes T) e act) {v : ℝ} (hv0 : 0 ≤ v) (hv : hoped T = ENNReal.ofReal v) {m : ℕ}
    (h1 : 2 * v + (m + 1 : ℕ) * Real.exp (-(T ^ 2 / 2)) < c) (h2 : v + ((m + 1 : ℕ) + 1) * Y < c) {h : H} (s : Shy M h) : act m h ≠ .ask := by
  intro ha
  obtain ⟨l, hl⟩ := hl m h
  rw [ha] at hl
  have T0 : 0 ≤ T := by linarith
  have ht := goes_meas (T := T)
  have hc' := cert_meas_of (B := hint T c) (M := M) ht
  obtain ⟨x, hx⟩ : ∃ x : ℝ, x = (m + 1 : ℕ) := ⟨_, rfl⟩
  have x1 : 1 ≤ x := by rw [hx]; exact_mod_cast Nat.succ_le_succ (Nat.zero_le m)
  have x0 : 0 < x := by linarith
  have ex : ((m + 1 : ℕ) : ℝ≥0∞) = ENNReal.ofReal x := by rw [hx, ENNReal.ofReal_natCast]
  rw [ex] at hl; rw [← hx] at h1 h2
  have Xt : ENNReal.ofReal x ≠ ⊤ := ENNReal.ofReal_ne_top
  have sl : 1 + (e : ℝ≥0∞) * (ENNReal.ofReal x)⁻¹ ≤ ENNReal.ofReal (1 + 1 / x) := by
    rw [ENNReal.ofReal_add zero_le_one (by positivity), ENNReal.ofReal_one, one_div, ENNReal.ofReal_inv_of_pos x0]
    exact add_le_add le_rfl (mul_le_of_le_one_left' (by exact_mod_cast he))
  have up : ∀ (u : Way) {b : ℝ}, 0 ≤ b → plan (hint T c) M (goes T) [u] (ENNReal.ofReal x) h ≤ ENNReal.ofReal b → plan (hint T c) M (goes T) (.ask :: l) (ENNReal.ofReal x) h ≤ ENNReal.ofReal ((1 + 1 / x) * b) := fun u b b0 k => by
    rw [ENNReal.ofReal_mul (by positivity)]
    exact hl.trans (mul_le_mul' sl ((listed_le _ h u []).trans k))
  have ps : plan (hint T c) M (goes T) [.stay] (ENNReal.ofReal x) h ≤ ENNReal.ofReal (v + x * v) := by
    rw [plan, shy_stay s, ENNReal.ofReal_add hv0 (by positivity), ENNReal.ofReal_mul x0.le, ← hv, ← shy_cert hY hc T0 s]
    exact add_le_add le_rfl ((next_mul _ M Xt h _).le.trans (mul_le_mul_right (cert_next hY ht h _) _))
  have pg : plan (hint T c) M (goes T) [.go] (ENNReal.ofReal x) h ≤ ENNReal.ofReal (v + T + x * Y) := by
    rw [plan, shy_go hY hc T0 s, ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_add hv0 T0, ← hv, ENNReal.ofReal_mul x0.le]
    refine add_le_add le_rfl ((next_goes _ M (g := fun _ => ENNReal.ofReal x * ENNReal.ofReal Y) fun o h' g => ?_).trans (next_const _ M hY _ h _).le)
    exact mul_le_mul_right (cert_known hY hc h' hY (go_tells hY g)) _
  have as : lacks (hint T c) M (goes T) h .ask = ENNReal.ofReal (v + c) := by rw [ask_lacks hc, shy_stay s, ENNReal.ofReal_add hv0 hc, hv]
  have ix : 1 / x * x = 1 := by field_simp
  have ix0 : 0 < 1 / x := by positivity
  have ix1 : 1 / x ≤ 1 := by rw [div_le_one x0]; exact x1
  have u1 := up .stay (by positivity) ps
  have u2 := up .go (by positivity) pg
  by_cases hg : Way.go ∈ l
  · have lo : ENNReal.ofReal (v + c + (v + T)) ≤ plan (hint T c) M (goes T) (.ask :: l) (ENNReal.ofReal x) h := by
      rw [plan, as, ENNReal.ofReal_add (p := v + c) (by positivity) (by positivity), ENNReal.ofReal_add hv0 T0, ← hv, ← shy_go hY hc T0 s, ← lacks_next (B := hint T c) (M := M) hY ht h .go .ask]
      exact add_le_add le_rfl (next_mono _ M (pays hY ht l hg) h _)
    have w1 := (ENNReal.ofReal_le_ofReal_iff (by positivity)).1 (lo.trans u1)
    have w2 := (ENNReal.ofReal_le_ofReal_iff (by positivity)).1 (lo.trans u2)
    have a1 : (1 + 1 / x) * (v + x * v) = v * (1 + 1 / x) + x * v + v * (1 / x * x) := by ring
    have a2 : (1 + 1 / x) * (v + T + x * Y) = v + T + x * Y + 1 / x * v + 1 / x * T + (1 / x * x) * Y := by ring
    rw [a1, ix] at w1; rw [a2, ix] at w2
    have a3 : 1 / x * v ≤ v := mul_le_of_le_one_left hv0 ix1
    have xY : 0 ≤ (x + 1) * Y := by positivity
    rcases le_total (x * v) T with k | k
    · nlinarith
    · have a4 : 1 / x * T ≤ v := by
        calc _ ≤ 1 / x * (x * v) := by gcongr
          _ = v := by rw [← mul_assoc, ix, one_mul]
      nlinarith
  · have hg' : ∀ u ∈ l, u ≠ Way.go := fun u hu k => hg (k ▸ hu)
    have lo : ENNReal.ofReal (v + c + x * v) ≤ plan (hint T c) M (goes T) (.ask :: l) (ENNReal.ofReal x) h + ENNReal.ofReal (x * Real.exp (-(T ^ 2 / 2))) := by
      rw [plan, as, ENNReal.ofReal_add (p := v + c) (by positivity) (by positivity), add_assoc, ENNReal.ofReal_mul x0.le, ENNReal.ofReal_mul x0.le, ← hv, ← shy_alone s, ← shy_stay (c := c) s]
      refine add_le_add le_rfl ?_
      calc _ = next (hint T c) M (fun h => ENNReal.ofReal x * lacks (hint T c) M (goes T) h .stay) h .ask := by rw [next_mul _ M Xt, lacks_next hY ht]
        _ ≤ next (hint T c) M (fun h => plan (hint T c) M (goes T) l (ENNReal.ofReal x) h + ENNReal.ofReal x * alone M T h) h .ask := next_goes _ M fun o h' g => no_go hY hc hT Xt l hg' h' (apart_goes (by decide) _ _ _ g s.apart)
        _ = _ := by rw [next_add _ M (plan_meas ht hc' l _), next_mul _ M Xt, alone_next hY]
    have w := lo.trans (add_le_add u1 le_rfl)
    rw [← ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_le_ofReal_iff (by positivity)] at w
    have a1 : (1 + 1 / x) * (v + x * v) = v * (1 + 1 / x) + x * v + v * (1 / x * x) := by ring
    rw [a1, ix] at w
    have a3 : v * (1 / x) ≤ v := mul_le_of_le_one_right hv0 ix1
    nlinarith

lemma next_stay (hY : 0 < Y) {f : H → ℝ≥0∞} {h : H} {b : ℝ≥0∞} (hf : ∀ h', Same M h h' → b ≤ f h') : b ≤ next (hint T c) M f h .stay :=
  (next_const (hint T c) M hY b h _).ge.trans (next_goes _ M fun _ h' g => hf h' (stay_tells g))

/-- **What it loses**: it stays, and loses what it hopes for, or goes at some time, and loses `T`. -/
lemma never (hY : 0 < Y) (hc : 0 ≤ c) (hT : 1 ≤ T) {e : ℝ≥0} (he : e ≤ 1) {act : ℕ → H → Way} (hl : Lives (hint T c) M (goes T) e act) {v : ℝ} (hv0 : 0 ≤ v) (hv : hoped T = ENNReal.ofReal v) {N : ℕ}
    (h1 : 2 * v + N * Real.exp (-(T ^ 2 / 2)) < c) (h2 : v + (N + 1) * Y < c) (n) : ∀ m, m + n ≤ N → ∀ h, Shy M h → min (n * hoped T) (ENNReal.ofReal T) ≤ lost (hint T c) M (goes T) act n m h := by
  induction n with
  | zero => intro m _ h _; simp
  | succ n ih =>
    intro m hm h s
    have mN : ((m + 1 : ℕ) : ℝ) ≤ N := by exact_mod_cast (by omega : m + 1 ≤ N)
    have na := never_asks hY hc hT he hl hv0 hv (m := m) (lt_of_le_of_lt (by gcongr) h1) (lt_of_le_of_lt (by gcongr) h2) s
    rw [lost]
    cases hu : act m h with
    | ask => exact absurd hu na
    | go =>
      refine (min_le_right _ _).trans (le_trans ?_ le_self_add)
      rw [shy_go hY hc (by linarith) s]; exact le_add_self
    | stay =>
      rw [shy_stay s]
      refine le_trans ?_ (add_le_add le_rfl (next_stay hY fun h' g => ih (m + 1) (by omega) h' ⟨g.1 ▸ s.1, g.2 ▸ s.2⟩))
      rw [← min_add_add_left]
      refine min_le_min (le_of_eq ?_) le_add_self
      push_cast; ring
end Agent

/-! ### One that goes by what it is told -/

section Rival
variable {H : Type*} [MeasurableSpace H] {Y T c : ℝ} {M : Mind Bool H Y}

/-- **The other**: it asks once, goes once if the first number seems to be a quarter of `T` or more, and then lives by the mean. -/
noncomputable def heeds (M : Mind Bool H Y) (T : ℝ) : ℕ → H → Way
  | 0, _ => .ask
  | 1, h => if T / 4 ≤ first ⬝ᵥ M.mean h then .go else .stay
  | _ + 2, h => own M T h

lemma dot_meas (x : Bool → ℝ) : Measurable fun h => x ⬝ᵥ M.mean h := meas_dot measurable_const M.mmean

lemma heeds_meas (m) : Measurable (heeds M T m) := by
  match m with
  | 0 => exact measurable_const
  | 1 => exact Measurable.ite (measurableSet_le measurable_const (dot_meas _)) measurable_const measurable_const
  | m + 2 => exact Measurable.ite (measurableSet_lt measurable_const ((dot_meas _).sub_const _)) measurable_const measurable_const

/-- To live by the mean loses no more than what isn't known now, each episode. -/
lemma heeds_on (hY : 0 < Y) (hc : 0 ≤ c) (n) : ∀ m h, lost (hint T c) M (goes T) (heeds M T) n (m + 2) h ≤ n * cert (hint T c) M (goes T) h := by
  induction n with
  | zero => intro m h; simp [lost]
  | succ n ih =>
    intro m h
    rw [lost, show heeds M T (m + 2) h = own M T h from rfl, own_lacks hY hc]
    refine (add_le_add le_rfl ((next_mono _ M (ih (m + 1)) h _).trans ((next_mul _ M (ENNReal.natCast_ne_top n) h _).le.trans (mul_le_mul_right (cert_next hY goes_meas h _) _)))).trans (le_of_eq ?_)
    push_cast; ring

/-- After the hint. -/
lemma heeds_told (hY : 0 < Y) (hc : 0 ≤ c) (hT : 4 ≤ T) (hTY : T * Y ≤ 1) (n : ℕ) {h : H} (s : Apart M h) (hC : first ⬝ᵥ M.C h *ᵥ first ≤ Y ^ 2) :
    lost (hint T c) M (goes T) (heeds M T) (n + 1) 1 h ≤ lacks (hint T c) M (goes T) h .stay + (n * ENNReal.ofReal Y + ENNReal.ofReal (T * Real.exp (-(T ^ 2 / 16)) + n * Real.exp (1 - 11 / 32 * T ^ 2)) * tilt M ((T / 4) • first) h) := by
  have T0 : 0 < T := by linarith
  have ht := goes_meas (T := T)
  set f := first ⬝ᵥ M.C h *ᵥ first with hf
  have f0 : 0 ≤ f := form_nonneg (M.pos h) _
  set μ := first ⬝ᵥ M.mean h with hμ
  have et : ENNReal.ofReal (Real.exp (T / 4 * μ)) ≤ tilt M ((T / 4) • first) h := by
    rw [tilt_is]
    have := form_nonneg (M.pos h) ((T / 4) • first)
    refine ENNReal.ofReal_le_ofReal (Real.exp_le_exp.2 ?_)
    rw [smul_dotProduct, smul_eq_mul]; linarith
  have nn : (n : ℝ≥0∞) = ENNReal.ofReal n := (ENNReal.ofReal_natCast n).symm
  have em : both ⬝ᵥ M.mean h = μ := by simpa using apart_mean s 1
  rw [lost, show heeds M T 1 h = if T / 4 ≤ μ then .go else .stay from rfl]
  split_ifs with k
  · have h1 : lacks (hint T c) M (goes T) h .go ≤ lacks (hint T c) M (goes T) h .stay + ENNReal.ofReal T := by
      rw [hint_lacks hY hc]
      refine add_le_add (cert_stay h) (ENNReal.ofReal_le_ofReal ?_)
      rw [hint_pay, goes, em]; change max 0 (μ - T) - (μ - T) ≤ T
      rcases le_total (μ - T) 0 with j | j
      · rw [max_eq_left j]; linarith
      · rw [max_eq_right j]; linarith
    have h2 : next (hint T c) M (lost (hint T c) M (goes T) (heeds M T) n (1 + 1)) h .go ≤ n * ENNReal.ofReal Y :=
      (next_goes _ M (g := fun _ => n * ENNReal.ofReal Y) fun o h' g => (heeds_on hY hc n 0 h').trans (mul_le_mul_right (cert_known hY hc h' hY (go_tells hY g)) _)).trans (next_const _ M hY _ h _).le
    have h3 : ENNReal.ofReal T ≤ ENNReal.ofReal (T * Real.exp (-(T ^ 2 / 16)) + n * Real.exp (1 - 11 / 32 * T ^ 2)) * tilt M ((T / 4) • first) h := by
      refine le_trans ?_ (mul_le_mul_right et _)
      rw [← ENNReal.ofReal_mul (by positivity)]
      refine ENNReal.ofReal_le_ofReal ?_
      have : 1 ≤ Real.exp (-(T ^ 2 / 16)) * Real.exp (T / 4 * μ) := by rw [← Real.exp_add]; exact Real.one_le_exp (by nlinarith)
      calc T ≤ T * (Real.exp (-(T ^ 2 / 16)) * Real.exp (T / 4 * μ)) := le_mul_of_one_le_right T0.le this
        _ ≤ _ := by rw [← mul_assoc]; gcongr; exact le_add_of_nonneg_right (by positivity)
    calc _ ≤ (lacks (hint T c) M (goes T) h .stay + ENNReal.ofReal T) + n * ENNReal.ofReal Y := add_le_add h1 h2
      _ ≤ _ := by rw [add_assoc, add_comm (ENNReal.ofReal T)]; exact add_le_add le_rfl (add_le_add le_rfl h3)
  · have k := not_le.1 k
    refine add_le_add le_rfl (((next_mono _ M (heeds_on hY hc n 0) h _).trans ((next_mul _ M (ENNReal.natCast_ne_top n) h _).le.trans (mul_le_mul_right ((cert_next hY ht h _).trans ((cert_stay h).trans (stay_tilt (a := 3 / 4 * T) (by linarith) h))) _))).trans (le_trans ?_ le_add_self))
    refine le_trans ?_ (mul_le_mul_right et _)
    rw [tilt_is, nn, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), apart_mean s, both_is, apart_form s, ← hf, ← hμ, ← Real.exp_add]
    refine ENNReal.ofReal_le_ofReal ?_
    have h1 : 3 / 4 * T * μ + ((3 / 4 * T) ^ 2 * f + (3 / 4 * T) ^ 2) / 2 + -(3 / 4 * T * T) ≤ 1 - 11 / 32 * T ^ 2 + T / 4 * μ := by
      have a1 : (T * Y) ^ 2 ≤ 1 := by have : 0 ≤ T * Y := by positivity
                                      nlinarith
      have a2 : T ^ 2 * f ≤ 1 := by
        calc _ ≤ T ^ 2 * Y ^ 2 := by gcongr
          _ = (T * Y) ^ 2 := by ring
          _ ≤ 1 := a1
      have a3 : T * μ ≤ T * (T / 4) := by gcongr
      nlinarith
    calc _ ≤ n * (Real.exp (1 - 11 / 32 * T ^ 2) * Real.exp (T / 4 * μ)) := by rw [← Real.exp_add]; gcongr
      _ ≤ _ := by rw [← mul_assoc]; gcongr; exact le_add_of_nonneg_left (by positivity)

/-- **What it loses.** -/
lemma heeds_loses (hY : 0 < Y) (hc : 0 ≤ c) (hT : 4 ≤ T) (hTY : T * Y ≤ 1) {v : ℝ} (hv0 : 0 ≤ v) (hv : hoped T = ENNReal.ofReal v) (n : ℕ) {h : H} (s : Shy M h) :
    lost (hint T c) M (goes T) (heeds M T) (n + 2) 0 h ≤ ENNReal.ofReal (2 * v + c + n * Y + T * Real.exp (-(T ^ 2 / 32)) + n * Real.exp (1 - 5 / 16 * T ^ 2)) := by
  have T0 : 0 < T := by linarith
  have ht := goes_meas (T := T)
  set K := T * Real.exp (-(T ^ 2 / 16)) + n * Real.exp (1 - 11 / 32 * T ^ 2) with hK
  have K0 : 0 ≤ K := by positivity
  have e : first ⬝ᵥ first = 1 := by simp [first, dotProduct]
  have et : tilt M ((T / 4) • first) h = ENNReal.ofReal (Real.exp (T ^ 2 / 32)) := by
    rw [tilt_is, s.1, s.2, one_mulVec, smul_dotProduct, smul_dotProduct, dotProduct_smul, e]
    refine congrArg ENNReal.ofReal (congrArg Real.exp ?_)
    simp only [dotProduct_zero, smul_eq_mul]; ring
  have h1 : next (hint T c) M (lost (hint T c) M (goes T) (heeds M T) (n + 1) (0 + 1)) h .ask ≤ hoped T + (n * ENNReal.ofReal Y + ENNReal.ofReal K * tilt M ((T / 4) • first) h) := by
    refine (next_goes _ M fun o h' g => heeds_told hY hc hT hTY n (apart_goes (by decide) _ _ _ g s.apart) (ask_tells hY g)).trans (le_of_eq ?_)
    rw [next_add _ M (lacks_meas ht _), lacks_next hY ht, shy_stay s, next_add _ M measurable_const, next_const _ M hY, next_mul _ M ENNReal.ofReal_ne_top, tilt_next M _ hY]
  rw [lost, show heeds M T 0 h = Way.ask from rfl, ask_lacks hc, shy_stay s]
  refine (add_le_add le_rfl h1).trans (le_of_eq ?_)
  rw [et, hv, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul K0, ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine congrArg ENNReal.ofReal ?_
  have a1 : Real.exp (-(T ^ 2 / 16)) * Real.exp (T ^ 2 / 32) = Real.exp (-(T ^ 2 / 32)) := by rw [← Real.exp_add]; congr 1; ring
  have a2 : Real.exp (1 - 11 / 32 * T ^ 2) * Real.exp (T ^ 2 / 32) = Real.exp (1 - 5 / 16 * T ^ 2) := by rw [← Real.exp_add]; congr 1; ring
  rw [hK, ← a1, ← a2]; ring

/-! ### How much is hoped for at the start -/

lemma hoped_le (hT : 2 ≤ T) {h : H} (s : Shy M h) : hoped T ≤ ENNReal.ofReal (Real.exp (-(T ^ 2 / 4))) := by
  have e : both ⬝ᵥ both = 2 := by simp [both, dotProduct]
  rw [← shy_stay (c := 0) s]
  refine (stay_tilt (a := T / 2) (by linarith) h).trans (le_of_eq ?_)
  rw [tilt_is, ← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add, s.1, s.2, one_mulVec, smul_dotProduct, smul_dotProduct, dotProduct_smul, e]
  refine congrArg ENNReal.ofReal (congrArg Real.exp ?_)
  simp only [dotProduct_zero, smul_eq_mul]; ring

lemma hoped_ge (hT : 0 ≤ T) : ENNReal.ofReal (Real.exp (-(T ^ 2 / 4 + T + 5))) ≤ hoped T := by
  set S : Set (Bool → ℝ) := Set.pi Set.univ fun _ => Set.Icc (T / 2 + 1 / 2) (T / 2 + 1) with hS
  have mS : MeasurableSet S := .univ_pi fun _ => measurableSet_Icc
  have vS : volume S = ENNReal.ofReal (1 / 4) := by
    rw [hS, volume_pi_pi]
    simp only [Real.volume_Icc, prod_const, card_univ, Fintype.card_bool]
    rw [← ENNReal.ofReal_pow (by linarith)]; congr 1; ring
  have h1 : ∀ w ∈ S, ENNReal.ofReal ((2 * Real.pi)⁻¹ * Real.exp (-(T / 2 + 1) ^ 2)) ≤ ENNReal.ofReal (Belief.normalVec 1 0 w) * ENNReal.ofReal (goes T w) := fun w hw => by
    have a := hw true trivial; have b := hw false trivial
    simp only [Set.mem_Icc] at a b
    have g1 : 1 ≤ goes T w := by
      refine le_trans ?_ (le_max_right _ _)
      simp only [both, dotProduct, Fintype.sum_bool]; linarith
    refine le_trans ?_ (le_mul_of_one_le_right' (by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal g1))
    refine ENNReal.ofReal_le_ofReal ?_
    have e1 : √(2 * Real.pi) ^ Fintype.card Bool * √(1 : Matrix Bool Bool ℝ).det = 2 * Real.pi := by
      rw [det_one, Real.sqrt_one, mul_one, Fintype.card_bool, Real.sq_sqrt (by positivity)]
    rw [Belief.normalVec, e1]
    have e2 : Belief.energy 1 0 w = w true ^ 2 + w false ^ 2 := by simp [Belief.energy, dotProduct]; ring
    rw [e2]
    gcongr
    nlinarith [mul_self_nonneg (w true), mul_self_nonneg (w false)]
  have h2 : ENNReal.ofReal ((2 * Real.pi)⁻¹ * Real.exp (-(T / 2 + 1) ^ 2)) * volume S ≤ hoped T := by
    rw [← setLIntegral_const]
    exact (setLIntegral_mono' mS h1).trans (setLIntegral_le_lintegral _ _)
  refine le_trans ?_ h2
  rw [vS, ← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have e3 : Real.exp (-(T ^ 2 / 4 + T + 5)) = Real.exp (-4) * Real.exp (-(T / 2 + 1) ^ 2) := by rw [← Real.exp_add]; congr 1; ring
  rw [e3]
  have e4 : Real.exp (-4) ≤ (2 * Real.pi)⁻¹ * (1 / 4) := by
    have p4 := Real.pi_lt_four
    have : (32 : ℝ) ≤ Real.exp 4 := by
      have := Real.add_one_le_exp (1 / 4)
      have e : Real.exp 4 = Real.exp (1 / 4) ^ 16 := by rw [← Real.exp_natCast_mul]; norm_num
      rw [e]
      calc (32 : ℝ) ≤ (1 / 4 + 1) ^ 16 := by norm_num
        _ ≤ _ := by gcongr
    rw [Real.exp_neg, one_div, ← mul_inv]
    exact inv_anti₀ (by positivity) (by nlinarith [Real.pi_pos])
  calc _ ≤ (2 * Real.pi)⁻¹ * (1 / 4) * Real.exp (-(T / 2 + 1) ^ 2) := by gcongr
    _ = _ := by ring
end Rival

/-! ### There is such an agent, and such a record -/

section There
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ} {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ}

/-- With finitely many ways, where something isn't known at any record, and what a list loses has a bound. -/
theorem there_is_one [Finite U] [Nonempty U] (ht : Measurable top) {e : ℝ≥0} (he : 0 < e) (h0 : ∀ h, cert B M top h ≠ 0) (hf : ∀ (X : ℕ) h, listed B M top X h ≠ ⊤) : ∃ act : ℕ → H → U, (∀ m, Measurable (act m)) ∧ Lives B M top e act := by
  classical
  obtain ⟨a, sa⟩ := exists_surjective_nat U
  have hc := cert_meas_of (B := B) (M := M) ht
  set via : ℕ → U → H → ℝ≥0∞ := fun X u h => ⨅ l : List U, plan B M top (u :: l) X h with hvia
  have mv : ∀ X u, Measurable (via X u) := fun X u => Measurable.iInf fun l => plan_meas ht hc _ _
  have ev : ∀ X h, listed B M top (X : ℕ) h = ⨅ u, via X u h := fun X h => iInf_prod
  have ex : ∀ m h, ∃ i, via (m + 1) (a i) h ≤ listed B M top (m + 1 : ℕ) h := fun m h => by
    obtain ⟨u, hu⟩ := exists_eq_ciInf_of_finite (f := fun u => via (m + 1) u h)
    obtain ⟨i, rfl⟩ := sa u
    exact ⟨i, by rw [ev]; exact hu.le⟩
  refine ⟨fun m h => a (Nat.find (ex m h)), fun m => ?_, fun m h => ?_⟩
  · exact (measurable_from_nat (f := a)).comp (measurable_find (ex m) fun i => measurableSet_le (mv _ _) (listed_meas ht _))
  · have h1 := Nat.find_spec (ex m h)
    set u := a (Nat.find (ex m h))
    have l0 : listed B M top (m + 1 : ℕ) h ≠ 0 := fun k => h0 h (le_antisymm ((le_iInf fun p : U × List U => (iInf_le _ p.1).trans le_self_add).trans k.le) zero_le)
    have h2 : listed B M top (m + 1 : ℕ) h < (1 + e * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * listed B M top (m + 1 : ℕ) h := by
      rw [add_mul, one_mul]
      refine ENNReal.lt_add_right (hf _ h) (mul_ne_zero (mul_ne_zero (by exact_mod_cast he.ne') (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _))) l0)
    obtain ⟨l, hl⟩ := iInf_lt_iff.1 (h1.trans_lt h2)
    exact ⟨l, hl.le⟩

open Classical in
/-- The filter itself as the record, for any hidden numbers. -/
noncomputable def filter (k : Type*) [Fintype k] [DecidableEq k] (hY : 0 < Y) : Mind k ({P : Matrix k k ℝ // P.PosDef} × (k → ℝ)) Y where
  C h := h.1
  mean h := h.2
  nx h z y := (⟨Belief.stepP (Y ^ 2) z h.1, Belief.stepP_posDef (by positivity) h.1.2⟩, h.2 + (y - z ⬝ᵥ h.2) • Belief.gain (Y ^ 2) h.1 z)
  pos h := h.1.2
  mC := measurable_subtypeVal.comp measurable_fst
  mmean := measurable_snd
  mnx := by
    have mP : Measurable fun p : ({P : Matrix k k ℝ // P.PosDef} × (k → ℝ)) × (k → ℝ) × ℝ => (p.1.1 : Matrix k k ℝ) := measurable_subtypeVal.comp measurable_fst.fst
    have mz : Measurable fun p : ({P : Matrix k k ℝ // P.PosDef} × (k → ℝ)) × (k → ℝ) × ℝ => p.2.1 := measurable_snd.fst
    have mg := fun i => meas_gain (Y ^ 2) mP mz i
    refine Measurable.prodMk (Measurable.subtype_mk (meas_kda mg mz measurable_const mP)) (measurable_fst.snd.add ?_)
    exact Measurable.of_eval fun i => (measurable_snd.snd.sub (meas_dot mz measurable_fst.snd)).mul (mg i)
  C_nx _ _ _ := rfl
  mean_nx _ _ _ := rfl
end There

section Hint
variable {H : Type*} [MeasurableSpace H] {Y T c : ℝ} {M : Mind Bool H Y}

lemma goes_cont : Continuous (goes T) := by unfold goes dotProduct; fun_prop

lemma hint_cert_pos (hY : 0 < Y) (hc : 0 ≤ c) (hT : 0 < T) (h : H) : cert (hint T c) M (goes T) h ≠ 0 := by
  rw [← own_lacks hY hc]
  set u := own M T h with hu
  have hu' : u ≠ .ask := by rw [hu, own]; split_ifs <;> decide
  intro h0
  have c0 : Continuous fun w => goes T w - (hint T c).pay w u := goes_cont.sub (by unfold Body.pay dotProduct; fun_prop)
  have c1 : Continuous fun w => Belief.normalVec (M.C h) (M.mean h) w * (goes T w - (hint T c).pay w u) := (normalVec_cont _ _).mul c0
  have e : lacks (hint T c) M (goes T) h u = ∫⁻ w, ENNReal.ofReal (Belief.normalVec (M.C h) (M.mean h) w * (goes T w - (hint T c).pay w u)) := lintegral_congr fun w => (ENNReal.ofReal_mul (normalVec_nonneg _ _ _)).symm
  rw [e, lintegral_eq_zero_iff c1.measurable.ennreal_ofReal] at h0
  have h1 := (ENNReal.continuous_ofReal.comp c1).ae_eq_iff_eq volume (g := fun _ => 0) continuous_const |>.1 h0
  have p : ∀ w, 0 < Belief.normalVec (M.C h) (M.mean h) w := fun w => by
    have := (M.pos h).det_pos
    unfold Belief.normalVec; positivity
  have h2 : ∀ w, goes T w - (hint T c).pay w u ≤ 0 := fun w => by
    have := congrFun h1 w
    simp only [Function.comp, ENNReal.ofReal_eq_zero] at this
    exact nonpos_of_mul_nonpos_right this (p w)
  cases k : u with
  | ask => exact hu' k
  | stay =>
    have := h2 fun _ => T
    rw [k, hint_pay, goes] at this
    have q := le_max_right 0 (both ⬝ᵥ (fun _ => T : Bool → ℝ) - T)
    simp only [both, dotProduct, Fintype.sum_bool] at this q; linarith
  | go =>
    have := h2 0
    rw [k, hint_pay, goes] at this
    have q := le_max_left 0 (both ⬝ᵥ (0 : Bool → ℝ) - T)
    rw [dotProduct_zero] at this q; linarith

lemma hint_fin (hY : 0 < Y) (X : ℕ) (h : H) : listed (hint T c) M (goes T) X h ≠ ⊤ := by
  have s : lacks (hint T c) M (goes T) h .stay ≠ ⊤ := ne_top_of_le_ne_top (by rw [tilt_is]; exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top ENNReal.ofReal_ne_top) (stay_tilt le_rfl h)
  refine ne_top_of_le_ne_top ?_ (listed_le X h .stay [])
  refine ENNReal.add_ne_top.2 ⟨s, ne_top_of_le_ne_top ?_ ((next_mul _ M (ENNReal.natCast_ne_top X) h _).le.trans (mul_le_mul_right ((cert_next hY goes_meas h _).trans (cert_stay h)) _))⟩
  exact ENNReal.mul_ne_top (ENNReal.natCast_ne_top X) s

/-! ### The two, side by side -/

/-- The length of the life. -/
noncomputable def long (T : ℝ) : ℕ := ⌈T / (hoped T).toReal⌉₊

/-- **Lists chosen anew fail.** The hint costs `exp (- T)` and the noise is `exp (- T ^ 2)`. The agent of lists loses `T` or more; the other at most `3 exp (- T)`, in a life of `exp (T ^ 2)` episodes at most. -/
theorem lists_lose (hT : 64 ≤ T) (M : Mind Bool H (Real.exp (-T ^ 2))) {h : H} (s : Shy M h) {e : ℝ≥0} (he : e ≤ 1) {act : ℕ → H → Way} (ha : ∀ m, Measurable (act m)) (hl : Lives (hint T (Real.exp (-T))) M (goes T) e act) :
    0 < long T ∧ Real.log (long T) ≤ T ^ 2 ∧
      ENNReal.ofReal T ≤ ∫⁻ w, M.bel h w * (hint T (Real.exp (-T))).lose M (goes T) (run act (long T)) (long T) w h ∧
      ∫⁻ w, M.bel h w * (hint T (Real.exp (-T))).lose M (goes T) (run (heeds M T) (long T)) (long T) w h ≤ ENNReal.ofReal (3 * Real.exp (-T)) := by
  have hY : 0 < Real.exp (-T ^ 2) := Real.exp_pos _
  have hc : 0 ≤ Real.exp (-T) := (Real.exp_pos _).le
  have T0 : 0 < T := by linarith
  have up := hoped_le (T := T) (by linarith) s
  have lo := hoped_ge T0.le
  set v := (hoped T).toReal with hvd
  have ft : hoped T ≠ ⊤ := ne_top_of_le_ne_top ENNReal.ofReal_ne_top up
  have hv : hoped T = ENNReal.ofReal v := (ENNReal.ofReal_toReal ft).symm
  have v0' : 0 ≤ v := ENNReal.toReal_nonneg
  rw [hv, ENNReal.ofReal_le_ofReal_iff (Real.exp_pos _).le] at up
  rw [hv, ENNReal.ofReal_le_ofReal_iff v0'] at lo
  have v0 : 0 < v := (Real.exp_pos _).trans_le lo
  set N := long T with hN
  have N1 : T ≤ N * v := by rw [← div_le_iff₀ v0]; exact Nat.le_ceil _
  have N2 : (N : ℝ) ≤ Real.exp (T ^ 2 / 4 + 2 * T + 5) := by
    have a1 : (N : ℝ) < T / v + 1 := Nat.ceil_lt_add_one (by positivity)
    have a2 : T / v ≤ T * Real.exp (T ^ 2 / 4 + T + 5) := by
      rw [div_le_iff₀ v0, mul_assoc]
      refine le_mul_of_one_le_right T0.le ?_
      calc (1 : ℝ) = Real.exp (T ^ 2 / 4 + T + 5) * Real.exp (-(T ^ 2 / 4 + T + 5)) := by rw [← Real.exp_add]; simp
        _ ≤ _ := by gcongr
    have a3 : 1 ≤ Real.exp (T ^ 2 / 4 + T + 5) := Real.one_le_exp (by positivity)
    have a4 := Real.add_one_le_exp T
    calc (N : ℝ) ≤ (T + 1) * Real.exp (T ^ 2 / 4 + T + 5) := by linarith
      _ ≤ Real.exp T * Real.exp (T ^ 2 / 4 + T + 5) := by gcongr
      _ = _ := by rw [← Real.exp_add]; congr 1; ring
  have q0 := Real.exp_pos (-T)
  have small : ∀ x, x ≤ -T - 3 → Real.exp x ≤ Real.exp (-T) / 8 := fun x hx => by
    have a : (8 : ℝ) ≤ Real.exp 3 := by
      have := Real.add_one_le_exp (1 : ℝ)
      have e : Real.exp 3 = Real.exp 1 ^ 3 := by rw [← Real.exp_natCast_mul]; norm_num
      rw [e]; calc (8 : ℝ) ≤ (1 + 1) ^ 3 := by norm_num
        _ ≤ _ := by gcongr
    refine (Real.exp_le_exp.2 hx).trans ?_
    rw [Real.exp_sub]
    exact div_le_div_of_nonneg_left q0.le (by norm_num) a
  have TT : 64 * T ≤ T ^ 2 := by nlinarith
  have nx : ∀ x, x ≤ -(T ^ 2 / 4) - 3 * T - 8 → N * Real.exp x ≤ Real.exp (-T) / 8 := fun x hx => by
    calc _ ≤ Real.exp (T ^ 2 / 4 + 2 * T + 5) * Real.exp x := by gcongr
      _ = Real.exp (T ^ 2 / 4 + 2 * T + 5 + x) := (Real.exp_add _ _).symm
      _ ≤ _ := small _ (by linarith)
  have b1 : v ≤ Real.exp (-T) / 8 := up.trans (small _ (by linarith))
  have b2 : N * Real.exp (-(T ^ 2 / 2)) ≤ Real.exp (-T) / 8 := nx _ (by linarith)
  have b3 : N * Real.exp (-T ^ 2) ≤ Real.exp (-T) / 8 := nx _ (by linarith)
  have b4 : N * Real.exp (1 - 5 / 16 * T ^ 2) ≤ Real.exp (-T) / 8 := nx _ (by linarith)
  have b5 : Real.exp (-T ^ 2) ≤ Real.exp (-T) / 8 := small _ (by linarith)
  have b6 : T * Real.exp (-(T ^ 2 / 32)) ≤ Real.exp (-T) := by
    calc _ ≤ Real.exp T * Real.exp (-(T ^ 2 / 32)) := by gcongr; linarith [Real.add_one_le_exp T]
      _ = Real.exp (T + -(T ^ 2 / 32)) := (Real.exp_add _ _).symm
      _ ≤ _ := Real.exp_le_exp.2 (by linarith)
  have b7 : T * Real.exp (-T ^ 2) ≤ 1 := by
    calc _ ≤ Real.exp T * Real.exp (-T ^ 2) := by gcongr; linarith [Real.add_one_le_exp T]
      _ = Real.exp (T + -T ^ 2) := (Real.exp_add _ _).symm
      _ ≤ _ := Real.exp_le_one_iff.2 (by linarith)
  have q1 : Real.exp (-T) ≤ 1 := Real.exp_le_one_iff.2 (by linarith)
  have N3 : 2 ≤ N := by
    by_contra k
    have : (N : ℝ) ≤ 1 := by exact_mod_cast (by omega : N ≤ 1)
    nlinarith
  have ht := goes_meas (T := T)
  refine ⟨by omega, ?_, ?_, ?_⟩
  · refine (Real.log_le_log (by exact_mod_cast (by omega : 0 < N)) N2).trans ?_
    rw [Real.log_exp]; linarith
  · rw [lost_is hY ht ha _ _ le_rfl, Nat.sub_self]
    refine le_trans (le_min ?_ le_rfl) (never hY hc (by linarith) he hl v0' hv (N := N) (by linarith) (by linarith) N 0 (by omega) h s)
    rw [hv, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    exact ENNReal.ofReal_le_ofReal N1
  · rw [lost_is hY ht heeds_meas _ _ le_rfl, Nat.sub_self]
    obtain ⟨n, hn⟩ : ∃ n, N = n + 2 := ⟨N - 2, by omega⟩
    have nN : (n : ℝ) ≤ N := by exact_mod_cast (by omega : n ≤ N)
    have := heeds_loses hY hc (by linarith) b7 v0' hv n s
    rw [← hn] at this
    refine this.trans (ENNReal.ofReal_le_ofReal ?_)
    have c1 : n * Real.exp (-T ^ 2) ≤ N * Real.exp (-T ^ 2) := by gcongr
    have c2 : n * Real.exp (1 - 5 / 16 * T ^ 2) ≤ N * Real.exp (1 - 5 / 16 * T ^ 2) := by gcongr
    linarith

/-- **More than any power of the log.** Whatever `K` and `p`, there is a `T` such that the agent of lists loses more than `K (1 + log N) ^ p` times what the other does. -/
theorem beyond_logs {K : ℝ} (hK : 0 ≤ K) (p : ℕ) : ∃ T : ℝ, 64 ≤ T ∧ ∀ (M : Mind Bool H (Real.exp (-T ^ 2))) (h : H), Shy M h → ∀ e : ℝ≥0, e ≤ 1 → ∀ act : ℕ → H → Way, (∀ m, Measurable (act m)) → Lives (hint T (Real.exp (-T))) M (goes T) e act →
    ENNReal.ofReal (K * (1 + Real.log (long T)) ^ p) * ∫⁻ w, M.bel h w * (hint T (Real.exp (-T))).lose M (goes T) (run (heeds M T) (long T)) (long T) w h <
      ∫⁻ w, M.bel h w * (hint T (Real.exp (-T))).lose M (goes T) (run act (long T)) (long T) w h := by
  have lim := (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero (2 * p)).const_mul (3 * K * 2 ^ p)
  rw [mul_zero] at lim
  obtain ⟨T, h1, h2⟩ := ((lim.eventually_lt_const one_pos).and (Filter.eventually_ge_atTop 64)).exists
  refine ⟨T, h2, fun M h s e he act ha hl => ?_⟩
  obtain ⟨n0, l1, a1, a2⟩ := lists_lose h2 M s he ha hl
  have l0 : 0 ≤ Real.log (long T) := Real.log_natCast_nonneg _
  refine (mul_le_mul_right a2 _).trans_lt (lt_of_lt_of_le ?_ a1)
  rw [← ENNReal.ofReal_mul (by positivity)]
  refine (ENNReal.ofReal_lt_ofReal_iff (by linarith)).2 ?_
  calc _ ≤ K * (2 * T ^ 2) ^ p * (3 * Real.exp (-T)) := by gcongr; nlinarith
    _ = 3 * K * 2 ^ p * (T ^ (2 * p) * Real.exp (-T)) := by rw [mul_pow, ← pow_mul]; ring
    _ < 1 := h1
    _ < T := by linarith

/-- All in one, with nothing left open: such a body, record and agent there are. -/
theorem lists_fail {K : ℝ} (hK : 0 ≤ K) (p : ℕ) : ∃ (T : ℝ) (hY : 0 < Real.exp (-T ^ 2)) (h : {P : Matrix Bool Bool ℝ // P.PosDef} × (Bool → ℝ)) (act σ' : ℕ → {P : Matrix Bool Bool ℝ // P.PosDef} × (Bool → ℝ) → Way) (N : ℕ), 0 < N ∧ (∀ m, Measurable (act m)) ∧ (∀ n, Measurable (σ' n)) ∧
    Lives (hint T (Real.exp (-T))) (filter Bool hY) (goes T) 1 act ∧
      ENNReal.ofReal (K * (1 + Real.log N) ^ p) * ∫⁻ w, (filter Bool hY).bel h w * (hint T (Real.exp (-T))).lose (filter Bool hY) (goes T) σ' N w h <
        ∫⁻ w, (filter Bool hY).bel h w * (hint T (Real.exp (-T))).lose (filter Bool hY) (goes T) (run act N) N w h := by
  obtain ⟨T, h64, hT⟩ := beyond_logs (H := {P : Matrix Bool Bool ℝ // P.PosDef} × (Bool → ℝ)) hK p
  have hY := Real.exp_pos (-T ^ 2)
  have hc := (Real.exp_pos (-T)).le
  obtain ⟨act, ha, hl⟩ := there_is_one (B := hint T (Real.exp (-T))) (M := filter Bool hY) (top := goes T) goes_meas (e := 1) one_pos (hint_cert_pos hY hc (by linarith)) (hint_fin hY)
  have s : Shy (filter Bool hY) (⟨1, PosDef.one⟩, 0) := ⟨rfl, rfl⟩
  exact ⟨T, hY, _, act, run (heeds _ T) (long T), long T, (lists_lose h64 _ s le_rfl ha hl).1, ha, fun n => heeds_meas _, hl, hT _ _ s 1 le_rfl act ha hl⟩

/-- **So what `near_by_shares` asks of a body isn't true of every body with finitely many ways**, not even with a power of the log of the length for `R`. -/
theorem not_shared {K : ℝ} (hK : 0 ≤ K) (p : ℕ) : ∃ (T : ℝ) (hY : 0 < Real.exp (-T ^ 2)) (N : ℕ), 0 < N ∧ ¬ Shares (hint T (Real.exp (-T))) (filter Bool hY) (goes T) (1 / 192) (ENNReal.ofReal (K * (1 + Real.log N) ^ p)) (2 * N) := by
  obtain ⟨T, hY, h, act, σ', N, hN, ha, hσ, hl, h1⟩ := lists_fail (K := 90 * (K + 1)) (by positivity) (p + 1)
  refine ⟨T, hY, N, hN, fun hS => h1.not_ge ?_⟩
  have ht := goes_meas (T := T)
  have hc := cert_meas_of (B := hint T (Real.exp (-T))) (M := filter Bool hY) ht
  have hA : ∀ d, Measurable (ahead (hint T (Real.exp (-T))) (filter Bool hY) (goes T) d 0) := fun d => ahead_meas ht (hc.const_mul 0) d
  have l0 : 0 ≤ Real.log N := Real.log_natCast_nonneg N
  have l1 : 1 ≤ (1 + Real.log N) ^ p := one_le_pow₀ (by linarith)
  have hS' : Shares (hint T (Real.exp (-T))) (filter Bool hY) (goes T) (1 / 192) (ENNReal.ofReal ((K + 1) * (1 + Real.log N) ^ p)) (2 * N) := fun m hm hmS g => by
    obtain ⟨l, hl⟩ := hS m hm hmS g
    exact ⟨l, hl.trans (add_le_add (mul_le_mul_left (ENNReal.ofReal_le_ofReal (by gcongr; linarith)) _) le_rfl)⟩
  have h2 := near_by_shares (e := 1) (δ := 1 / 192) hY ht hc (fun X => listed_meas ht X) hA ha ENNReal.ofReal_ne_top (by rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (by nlinarith))
    (by rw [ENNReal.coe_one, one_div, show (96 : ℝ≥0∞) * (1 + 1) = 192 by norm_num, ENNReal.mul_inv_cancel (by norm_num) (by norm_num)]) hl hN hS' hσ h
  refine h2.trans (mul_le_mul_left ?_ _)
  have e1 : (15 : ℝ≥0∞) * (1 + ((1 : ℝ≥0) : ℝ≥0∞)) * ENNReal.ofReal ((K + 1) * (1 + Real.log N) ^ p) * ((Nat.log 2 N + 3 : ℕ) : ℝ≥0∞) = ENNReal.ofReal (30 * ((K + 1) * (1 + Real.log N) ^ p) * (Nat.log 2 N + 3 : ℕ)) := by
    rw [ENNReal.ofReal_mul (p := 30 * ((K + 1) * (1 + Real.log N) ^ p)) (by positivity), ENNReal.ofReal_mul (p := 30) (by norm_num), ENNReal.ofReal_natCast, ENNReal.coe_one]
    congr 2; norm_num
  rw [e1]
  refine ENNReal.ofReal_le_ofReal ?_
  have l2 : (Nat.log 2 N : ℝ) ≤ 2 * Real.log N := by
    have a1 : ((2 ^ Nat.log 2 N : ℕ) : ℝ) ≤ N := by exact_mod_cast Nat.pow_log_le_self 2 hN.ne'
    have a2 := Real.log_le_log (by positivity) a1
    push_cast at a2; rw [Real.log_pow] at a2
    have a3 : (1 : ℝ) / 2 ≤ Real.log 2 := by have := Real.one_sub_inv_le_log_of_pos (x := 2) (by norm_num); linarith
    have : (Nat.log 2 N : ℝ) * (1 / 2) ≤ Nat.log 2 N * Real.log 2 := by gcongr
    linarith
  push_cast
  calc _ ≤ 30 * ((K + 1) * (1 + Real.log N) ^ p) * (3 * (1 + Real.log N)) := by gcongr; linarith
    _ = _ := by ring
end Hint
end Lists
end Bamdp

#print axioms Bamdp.Lists.empty_too
#print axioms Bamdp.Lists.rolls
#print axioms Bamdp.Lists.as_long_again
#print axioms Bamdp.Lists.shares_of
#print axioms Bamdp.Lists.by_shares
#print axioms Bamdp.Lists.near_by_shares
#print axioms Bamdp.Lists.there_is_one
#print axioms Bamdp.Lists.tilt_is
#print axioms Bamdp.Lists.no_go
#print axioms Bamdp.Lists.never_asks
#print axioms Bamdp.Lists.never
#print axioms Bamdp.Lists.heeds_loses
#print axioms Bamdp.Lists.lists_lose
#print axioms Bamdp.Lists.beyond_logs
#print axioms Bamdp.Lists.lists_fail
#print axioms Bamdp.Lists.not_shared
