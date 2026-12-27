import BamdpUntilWrong

/-!
# What lies within the agent needn't be found by trying

`BamdpHowManyLives`: where a link between two ways to ACT could be in `N` places and only the return is shown, any agent needs on the order of `N` tries, if all places share one budget. What to keep, how to write and how to read it are links too, and there are far more places for them. But they are in the agent, not in the world, and the agent can work out what it would have done.

The world answers by any law that hangs on all that was seen and done. A way (`Way`) holds any inner state, with chance if it likes; at each turn it sees, acts and writes.

* `splits`: the chance of a record is the world's part times the way's own part (`own`), and the way's own part is worked out from the record by running the way on it. No law of the world comes in.
* `sign`: let a private fair sign say which of two ways lives. The mean of the sign for all that is seen from outside is `(own b - own a) / (own b + own a)`. That is the `d` which `BamdpAstraCredit` is given.
* `hindsight`: `n` lives of one way `b` are on record, and there are `N` ways, however built inside, none of which does a whole record more than `C` times as often as `b`. Weigh the returns by `own i / own b` and take the way that comes out best. In the mean it earns at most `C √(2 log N / n)` less than the best of the `N` (returns between 0 and 1).

**Reading.** At one `C`, `n` grows with the LOG of the number of ways. Two ways that act alike are one way to the record, however they differ inside. So:

* What has to be tried is what the world has to answer: acts. Keeping, writing and reading can be judged on lives already lived, by ways that didn't keep, write or read so.
* So of the trap of `BamdpHeldVariation` one part goes: KEEPING needn't vary at all, for the record keeps. Looking has to, and so have the ACTS by which news is used: they must have come after looks on record, with some chance, though they need not have hung on what was seen. With no looks, or none of those acts, there is no `C`. If they are `m` acts, each taken by itself with chance `t`, after a look with chance `q`, `C` is `1 / (q t ^ m)`, as bad as the trap.
* The number of lives goes as `C² log N`, and `C` can hide an `N`: ways that surely do `N` different acts at the same sight force `C ≥ N`. So the gain over trying is for ways that differ inside and not in how rare their acts are.
* It asks that the record hold what was SEEN, not what the way wrote of it.

## Limits

* `C` is over the whole life. If ways differ in acts at `T` turns it can grow like a power `T`, and then this is no use. Judging act by act (`BamdpAstraCredit`) or by a critic shown the record is the way round, and isn't in this bound.
* It says which of `N` given ways is best. How to get to a good one is not here: near one way, the slope of the weighed return is the common policy gradient through the memory (by hand).
* Finitely many things to see and do; lives alike in law; the lives of one way.
* Not new in kind, from memory and not looked up: importance weights with a bounded ratio, and a union bound.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace Within

variable {O U M M' : Type*} [Fintype O] [Fintype U] [Fintype M] [Fintype M']

/-- What the world shows next, by all that was seen and done; newest first. -/
structure World (O U : Type*) [Fintype O] where
  shows : List (O × U) → O → ℝ
  pos : ∀ h o, 0 ≤ shows h o
  one : ∀ h, ∑ o, shows h o = 1

/-- A way to act, write and read, with inner states `M`. -/
structure Way (O U M : Type*) [Fintype U] [Fintype M] where
  start : M → ℝ
  start_pos : ∀ m, 0 ≤ start m
  start_one : ∑ m, start m = 1
  turn : M → O → U × M → ℝ
  turn_pos : ∀ m o x, 0 ≤ turn m o x
  turn_one : ∀ m o, ∑ x, turn m o x = 1

/-- The chance of a record with the inner state it ends in, as it is lived. -/
def lived (W : World O U) (a : Way O U M) : List (O × U) → M → ℝ
  | [], m => a.start m
  | (o, u) :: h, m' => ∑ m, lived W a h m * W.shows h o * a.turn m o (u, m')

/-- The way run on a record: no world in it. -/
def run (a : Way O U M) : List (O × U) → M → ℝ
  | [], m => a.start m
  | (o, u) :: h, m' => ∑ m, run a h m * a.turn m o (u, m')

/-- The world's part. -/
def world (W : World O U) : List (O × U) → ℝ
  | [] => 1
  | (o, _) :: h => world W h * W.shows h o

/-- The way's own part. -/
def own (a : Way O U M) (h : List (O × U)) : ℝ := ∑ m, run a h m

/-- The chance of a record. -/
def law (W : World O U) (a : Way O U M) (h : List (O × U)) : ℝ := ∑ m, lived W a h m

lemma lived_splits (W : World O U) (a : Way O U M) (h : List (O × U)) (m : M) : lived W a h m = world W h * run a h m := by
  induction h generalizing m with
  | nil => simp [lived, world, run]
  | cons x h ih =>
    obtain ⟨o, u⟩ := x
    simp only [lived, world, run, ih, mul_sum]
    exact sum_congr rfl fun m _ => by ring

/-- **The world's part comes out.** -/
theorem splits (W : World O U) (a : Way O U M) (h : List (O × U)) : law W a h = world W h * own a h := by
  simp only [law, own, lived_splits, mul_sum]

lemma run_pos (a : Way O U M) (h : List (O × U)) (m : M) : 0 ≤ run a h m := by
  induction h generalizing m with
  | nil => exact a.start_pos m
  | cons x h ih => exact sum_nonneg fun m _ => mul_nonneg (ih m) (a.turn_pos _ _ _)

lemma own_pos (a : Way O U M) (h : List (O × U)) : 0 ≤ own a h := sum_nonneg fun m _ => run_pos a h m

lemma world_pos (W : World O U) (h : List (O × U)) : 0 ≤ world W h := by
  induction h with
  | nil => exact zero_le_one
  | cons x h ih => exact mul_nonneg ih (W.pos _ _)

lemma law_pos (W : World O U) (a : Way O U M) (h : List (O × U)) : 0 ≤ law W a h := by
  rw [splits]; exact mul_nonneg (world_pos W h) (own_pos a h)

/-- **The mean of a private fair sign, for all that is seen from outside.** At every record, so in the mean against any `f` of the record too. -/
theorem sign (W : World O U) (a : Way O U M) (b : Way O U M') (h : List (O × U)) :
    1 / 2 * law W b h * (1 - (own b h - own a h) / (own b h + own a h)) + 1 / 2 * law W a h * (-1 - (own b h - own a h) / (own b h + own a h)) = 0 := by
  rw [splits, splits]
  rcases (add_nonneg (own_pos b h) (own_pos a h)).eq_or_lt with e | e
  · have ha : own a h = 0 := by linarith [own_pos b h, own_pos a h]
    have hb : own b h = 0 := by linarith [own_pos b h, own_pos a h]
    simp [ha, hb]
  · field_simp; ring

/-- All records of `T` turns have chance one together. -/
lemma law_one (W : World O U) (a : Way O U M) (T : ℕ) : ∑ h : Fin T → O × U, law W a (List.ofFn h) = 1 := by
  induction T with
  | zero => simp [law, lived, a.start_one]
  | succ T ih =>
    rw [← (Fin.consEquiv fun _ : Fin (T + 1) => O × U).sum_comp, Fintype.sum_prod_type, sum_comm, ← ih]
    refine sum_congr rfl fun h _ => ?_
    simp only [Fin.consEquiv_apply, List.ofFn_succ, Fin.cons_zero, Fin.cons_succ]
    set l := List.ofFn h
    calc ∑ x : O × U, law W a (x :: l) = ∑ o, ∑ m, lived W a l m * W.shows l o * ∑ x, a.turn m o x := by
          rw [Fintype.sum_prod_type]
          refine sum_congr rfl fun o _ => ?_
          simp only [law, lived, mul_sum, Fintype.sum_prod_type]
          rw [sum_congr rfl fun u _ => sum_comm, sum_comm]
      _ = ∑ m, lived W a l m * ∑ o, W.shows l o := by
          simp only [a.turn_one, mul_one, mul_sum]; exact sum_comm
      _ = law W a l := by simp only [W.one, mul_one, law]

/-! ## Many ways judged on the same lives -/

section Many
variable {H ι : Type*} [Fintype H] [Fintype ι] [Nonempty ι] {n : ℕ}

/-- The chance of `n` lives. -/
def lives (p : H → ℝ) (x : Fin n → H) : ℝ := ∏ j, p (x j)

lemma lives_prod (p : H → ℝ) (f : H → ℝ) : ∑ x : Fin n → H, lives p x * ∏ j, f (x j) = (∑ h, p h * f h) ^ n := by
  classical
  simp only [lives, ← prod_mul_distrib]
  have h := Finset.prod_univ_sum (fun _ : Fin n => (univ : Finset H)) (fun _ h => p h * f h)
  rw [Fintype.piFinset_univ] at h
  rw [← h, prod_const, card_univ, Fintype.card_fin]

variable {p : H → ℝ} (p0 : ∀ h, 0 ≤ p h) (p1 : ∑ h, p h = 1)
include p0 p1

lemma lives_one : ∑ x : Fin n → H, lives p x = 1 := by
  have := lives_prod (n := n) p fun _ => 1
  simpa [p1] using this

/-- Whichever is looked at, chosen by the lives themselves, its mean over the lives is near its mean. -/
lemma near {y : ι → H → ℝ} {C : ℝ} (C0 : 0 < C) (y0 : ∀ i, ∑ h, p h * y i h = 0) (yC : ∀ i h, |y i h| ≤ C) (c : (Fin n → H) → ι) {t : ℝ} (t0 : 0 < t) :
    ∑ x, lives p x * ∑ j, y (c x) (x j) ≤ (Real.log (Fintype.card ι) + n * ((t * C) ^ 2 / 2)) / t := by
  have k0 : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have L0 : ∀ x : Fin n → H, 0 ≤ lives p x := fun x => prod_nonneg fun j _ => p0 _
  set s : ℝ := n * ((t * C) ^ 2 / 2)
  set K : ℝ := Fintype.card ι * Real.exp s
  have K0 : 0 < K := by positivity
  have pt : ∀ x : Fin n → H, t * ∑ j, y (c x) (x j) ≤ Real.log K - 1 + (∑ i, ∏ j, Real.exp (t * y i (x j))) / K := fun x => by
    have h1 := Real.add_one_le_exp (t * ∑ j, y (c x) (x j) - Real.log K)
    rw [Real.exp_sub, Real.exp_log K0] at h1
    have h2 : Real.exp (t * ∑ j, y (c x) (x j)) ≤ ∑ i, ∏ j, Real.exp (t * y i (x j)) := by
      rw [mul_sum, Real.exp_sum]
      exact single_le_sum (f := fun i => ∏ j, Real.exp (t * y i (x j))) (fun i _ => prod_nonneg fun j _ => (Real.exp_pos _).le) (mem_univ (c x))
    have := div_le_div_of_nonneg_right h2 K0.le
    linarith
  have ex : ∑ x : Fin n → H, lives p x * ∑ i, ∏ j, Real.exp (t * y i (x j)) ≤ K := by
    simp only [mul_sum]
    rw [sum_comm]
    refine (sum_le_sum fun i _ => ?_ : _ ≤ ∑ _i : ι, Real.exp s).trans (le_of_eq (by simp [K]))
    rw [lives_prod p fun h => Real.exp (t * y i h)]
    refine (pow_le_pow_left₀ (sum_nonneg fun h _ => mul_nonneg (p0 h) (Real.exp_pos _).le) (UntilWrong.hoeffding p0 p1 (y0 i) C0 (yC i) t) n).trans (le_of_eq ?_)
    rw [← Real.exp_natCast_mul]
  rw [le_div_iff₀ t0]
  calc (∑ x, lives p x * ∑ j, y (c x) (x j)) * t = ∑ x, lives p x * (t * ∑ j, y (c x) (x j)) := by rw [sum_mul]; exact sum_congr rfl fun x _ => by ring
    _ ≤ ∑ x, lives p x * (Real.log K - 1 + (∑ i, ∏ j, Real.exp (t * y i (x j))) / K) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (pt x) (L0 x)
    _ = (Real.log K - 1) + (∑ x, lives p x * ∑ i, ∏ j, Real.exp (t * y i (x j))) / K := by
        have h1 : ∑ x : Fin n → H, lives p x * (Real.log K - 1) = Real.log K - 1 := by rw [← sum_mul, lives_one p0 p1, one_mul]
        rw [sum_congr rfl fun x _ => mul_add _ _ _, sum_add_distrib, h1, sum_div]
        exact congrArg _ (sum_congr rfl fun x _ => (mul_div_assoc _ _ _).symm)
    _ ≤ (Real.log K - 1) + 1 := by gcongr; exact (div_le_one K0).2 ex
    _ = _ := by rw [Real.log_mul k0.ne' (Real.exp_pos _).ne', Real.log_exp]; ring

/-- The best on the lives, beside any one. -/
lemma pick {z : ι → H → ℝ} {C : ℝ} (C0 : 0 < C) (z0 : ∀ i h, 0 ≤ z i h) (zC : ∀ i h, z i h ≤ C) (zm : ∀ i, ∑ h, p h * z i h ≤ C) (hn : 0 < n) (N2 : 2 ≤ Fintype.card ι)
    {c : (Fin n → H) → ι} (best : ∀ x i, ∑ j, z i (x j) ≤ ∑ j, z (c x) (x j)) (i : ι) :
    ∑ h, p h * z i h - ∑ x, lives p x * ∑ h, p h * z (c x) h ≤ C * √(2 * Real.log (Fintype.card ι) / n) := by
  have n0 : (0 : ℝ) < n := by exact_mod_cast hn
  have l0 : 0 < Real.log (Fintype.card ι) := Real.log_pos (by exact_mod_cast N2)
  let J : ι → ℝ := fun i => ∑ h, p h * z i h
  have J0 : ∀ i, 0 ≤ J i := fun i => sum_nonneg fun h _ => mul_nonneg (p0 h) (z0 i h)
  let y : ι → H → ℝ := fun i h => z i h - J i
  have ym : ∀ i, ∑ h, p h * y i h = 0 := fun i => by simp only [y, mul_sub, sum_sub_distrib, ← sum_mul, p1, one_mul, J, sub_self]
  have yC : ∀ i h, |y i h| ≤ C := fun i h => abs_le.2 ⟨by have := z0 i h; have := zm i; simp only [y, J]; linarith, by have := zC i h; have := J0 i; simp only [y]; linarith⟩
  have flat : ∑ x : Fin n → H, lives p x * ∑ j, y i (x j) = 0 := by
    have one : ∀ s : ℝ, 0 < s → ∑ x : Fin n → H, lives p x * ∑ j, y i (x j) ≤ n * (s * C ^ 2 / 2) := fun s s0 => by
      have h := near (n := n) (ι := Unit) p0 p1 (y := fun _ => y i) C0 (fun _ => ym i) (fun _ => yC i) (fun _ => ()) s0
      refine h.trans (le_of_eq ?_)
      simp; field_simp
    have two : ∀ s : ℝ, 0 < s → -∑ x : Fin n → H, lives p x * ∑ j, y i (x j) ≤ n * (s * C ^ 2 / 2) := fun s s0 => by
      have h := near (n := n) (ι := Unit) p0 p1 (y := fun _ h => -y i h) C0 (fun _ => by simp [ym i]) (fun _ h => by rw [abs_neg]; exact yC i h) (fun _ => ()) s0
      have e : ∑ x : Fin n → H, lives p x * ∑ j, -y i (x j) = -∑ x : Fin n → H, lives p x * ∑ j, y i (x j) := by simp [sum_neg_distrib]
      rw [e] at h
      refine h.trans (le_of_eq ?_)
      simp; field_simp
    have lim : ∀ a : ℝ, (∀ s : ℝ, 0 < s → a ≤ n * (s * C ^ 2 / 2)) → a ≤ 0 := fun a ha => by
      by_contra hc
      push Not at hc
      have := ha (a / (n * C ^ 2)) (by positivity)
      have e : (n : ℝ) * (a / (n * C ^ 2) * C ^ 2 / 2) = a / 2 := by field_simp
      linarith
    linarith [lim _ one, lim _ two]
  let t : ℝ := √(2 * Real.log (Fintype.card ι) / n) / C
  have r0 : 0 < √(2 * Real.log (Fintype.card ι) / n) := Real.sqrt_pos.2 (by positivity)
  have t0 : 0 < t := div_pos r0 C0
  have h := near (n := n) p0 p1 C0 ym yC c t0
  have rhs : (Real.log (Fintype.card ι) + n * ((t * C) ^ 2 / 2)) / t = n * (C * √(2 * Real.log (Fintype.card ι) / n)) := by
    have e : (t * C) ^ 2 = 2 * Real.log (Fintype.card ι) / n := by simp only [t]; rw [div_mul_cancel₀ _ C0.ne', Real.sq_sqrt (by positivity)]
    rw [e, div_eq_iff t0.ne']
    have e2 : √(2 * Real.log (Fintype.card ι) / n) * √(2 * Real.log (Fintype.card ι) / n) = 2 * Real.log (Fintype.card ι) / n := Real.mul_self_sqrt (by positivity)
    simp only [t]
    calc _ = n * (2 * Real.log (Fintype.card ι) / n) := by field_simp; ring
      _ = n * (√(2 * Real.log (Fintype.card ι) / n) * √(2 * Real.log (Fintype.card ι) / n)) := by rw [e2]
      _ = _ := by field_simp
  rw [rhs] at h
  have L0 : ∀ x : Fin n → H, 0 ≤ lives p x := fun x => prod_nonneg fun j _ => p0 _
  have cmp : ∑ x : Fin n → H, lives p x * (n * (J i - J (c x))) ≤ ∑ x, lives p x * ∑ j, y (c x) (x j) := by
    rw [← sub_nonneg, ← add_zero (_ - _), ← flat, ← sum_sub_distrib, ← sum_add_distrib]
    -- the best on the lives is at least as good there
    have : ∀ x : Fin n → H, lives p x * (n * (J i - J (c x))) + lives p x * ∑ j, y i (x j) ≤ lives p x * ∑ j, y (c x) (x j) := fun x => by
      rw [← mul_add]
      refine mul_le_mul_of_nonneg_left ?_ (L0 x)
      have := best x i
      simp only [y, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      linarith
    have := sum_le_sum fun x (_ : x ∈ (univ : Finset (Fin n → H))) => this x
    rw [sum_add_distrib, flat, add_zero] at this
    rw [sum_add_distrib, flat, add_zero, sum_sub_distrib]
    linarith
  have fin : n * (J i - ∑ x : Fin n → H, lives p x * J (c x)) ≤ n * (C * √(2 * Real.log (Fintype.card ι) / n)) := by
    refine le_trans (le_of_eq ?_) (cmp.trans h)
    have : ∀ x : Fin n → H, lives p x * (n * (J i - J (c x))) = n * (lives p x * J i - lives p x * J (c x)) := fun x => by ring
    simp only [this, ← mul_sum, sum_sub_distrib, ← sum_mul, lives_one p0 p1, one_mul]
  exact le_of_mul_le_mul_left fin n0

end Many

/-- What a way earns. -/
def earns (W : World O U) (T : ℕ) (R : List (O × U) → ℝ) (a : Way O U M) : ℝ := ∑ h : Fin T → O × U, law W a (List.ofFn h) * R (List.ofFn h)

/-- **Ways that weren't lived, judged on lives that were.** -/
theorem hindsight {ι : Type*} [Fintype ι] [Nonempty ι] {N : ι → Type*} [∀ i, Fintype (N i)] (W : World O U) (T : ℕ) {R : List (O × U) → ℝ} (R0 : ∀ h, 0 ≤ R h) (R1 : ∀ h, R h ≤ 1)
    (b : Way O U M) (a : ∀ i, Way O U (N i)) {C : ℝ} (C0 : 0 < C) (cover : ∀ i (h : Fin T → O × U), own (a i) (List.ofFn h) ≤ C * own b (List.ofFn h)) {n : ℕ} (hn : 0 < n) (N2 : 2 ≤ Fintype.card ι)
    {c : (Fin n → Fin T → O × U) → ι} (best : ∀ x i, ∑ j, own (a i) (List.ofFn (x j)) / own b (List.ofFn (x j)) * R (List.ofFn (x j)) ≤ ∑ j, own (a (c x)) (List.ofFn (x j)) / own b (List.ofFn (x j)) * R (List.ofFn (x j))) (i : ι) :
    earns W T R (a i) - ∑ x : Fin n → Fin T → O × U, (∏ j, law W b (List.ofFn (x j))) * earns W T R (a (c x)) ≤ C * √(2 * Real.log (Fintype.card ι) / n) := by
  let z : ι → (Fin T → O × U) → ℝ := fun i h => own (a i) (List.ofFn h) / own b (List.ofFn h) * R (List.ofFn h)
  have q0 : ∀ i (h : List (O × U)), 0 ≤ own (a i) h / own b h := fun i h => div_nonneg (own_pos _ _) (own_pos _ _)
  have qC : ∀ i (h : Fin T → O × U), own (a i) (List.ofFn h) / own b (List.ofFn h) ≤ C := fun i h => by
    rcases (own_pos b (List.ofFn h)).eq_or_lt with e | e
    · rw [← e, div_zero]; exact C0.le
    · exact (div_le_iff₀ e).2 (cover i h)
  have z0 : ∀ i h, 0 ≤ z i h := fun i h => mul_nonneg (q0 _ _) (R0 _)
  have zC : ∀ i h, z i h ≤ C := fun i h => (mul_le_of_le_one_right (q0 _ _) (R1 _)).trans (qC _ _)
  have same : ∀ i, ∑ h, law W b (List.ofFn h) * z i h = earns W T R (a i) := fun i => sum_congr rfl fun h _ => by
    simp only [z]
    rw [splits, splits]
    rcases (own_pos b (List.ofFn h)).eq_or_lt with e | e
    · have : own (a i) (List.ofFn h) = 0 := le_antisymm (by have := cover i h; rwa [← e, mul_zero] at this) (own_pos _ _)
      simp [this]
    · field_simp
  have p0 : ∀ h : Fin T → O × U, 0 ≤ law W b (List.ofFn h) := fun h => law_pos _ _ _
  have zm : ∀ i, ∑ h, law W b (List.ofFn h) * z i h ≤ C := fun i =>
    (sum_le_sum fun h _ => mul_le_mul_of_nonneg_left (zC i h) (p0 h)).trans (le_of_eq (by rw [← sum_mul, law_one, one_mul]))
  have h := pick p0 (law_one W b T) C0 z0 zC zm hn N2 (c := c) best i
  simp only [same] at h
  exact h

end Within
end Bamdp
#print axioms Bamdp.Within.splits
#print axioms Bamdp.Within.sign
#print axioms Bamdp.Within.hindsight
