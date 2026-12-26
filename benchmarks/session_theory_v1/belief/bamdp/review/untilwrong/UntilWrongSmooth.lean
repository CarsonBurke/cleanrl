import BamdpSmoothMemory

/-!
# Checks on `BamdpSmoothMemory`

* `Tally`, `no_use`: **wins and tries, unrounded, are the smaller memory.** They lose nothing and have `(N + 1) (N + 2) / 2` values an arm. Wherever the bound of `arms_enough` says anything at all, its rough memory has at least as many.
* `stuck`: rounding to the nearest of `M` means stops the write for good: from `2 M - 2` tries of an arm on its mean is never changed again.
* `kink_full`: `first` is met with equality; `kink` shows half of it.
* `own_fade`: in the worst case, with errors no larger than the items, the best fade is the world's own, whatever that is. `forget_sum` is the world that doesn't fade.
* `fade_pays`: in the mean, over items and errors that aren't linked, some fading always pays for a sum that must be kept.
* `mean_own`: but if the reader may scale what it reads, the world's own fade is the best in the mean as well.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace UntilWrongSmooth
open Ladder LossyMemory SmoothMemory

/-! ### Arms: the exact counts -/
section Arms
variable {A : Type*} [Fintype A] [Nonempty A] [DecidableEq A] {N : ℕ}

/-- Tries, and wins among them. -/
abbrev Tally (N : ℕ) := Σ c : Fin (N + 1), Fin (c + 1)

lemma tally_card : 2 * Fintype.card (Tally N) = (N + 1) * (N + 2) := by
  rw [Fintype.card_sigma]; simp only [Fintype.card_fin]
  rw [Fin.sum_univ_eq_sum_range fun c => c + 1]
  have h : ∀ n, 2 * ∑ i ∈ range n, (i + 1) = n * (n + 1) := fun n => by
    induction n with
    | zero => simp
    | succ n ih => rw [sum_range_succ, mul_add, ih]; ring
  exact h _

def tick (x : Tally N) (o : Bool) : Tally N := if h : x.1 + 1 < N + 1 then ⟨⟨x.1 + 1, h⟩, ⟨x.2 + o.toNat, by have := x.2.2; have := Bool.toNat_le o; simp only; omega⟩⟩ else x

/-- Written step by step, from itself and the last step. -/
def tally : List (A × Bool) → A → Tally N
  | [] => fun _ => ⟨0, 0⟩
  | s :: R => Function.update (tally R) s.1 (tick (tally R s.1) s.2)

noncomputable def mean (x : Tally N) : ℝ := ((x.2 : ℕ) + 1) / ((x.1 : ℕ) + 2)

lemma tally_is : ∀ R : List (A × Bool), R.length ≤ N → ∀ a, ((tally R a : Tally N).1 : ℕ) = cnt R a ∧ mean (tally R a : Tally N) = mn R a
  | [], _, a => by simp [tally, cnt, mn, mean]
  | s :: R, h, a => by
    have h' : R.length + 1 ≤ N := h
    obtain ⟨h1, h2⟩ := tally_is R (by omega) a
    have hc : cnt R a ≤ R.length := by rw [← cnt_sum]; exact single_le_sum (f := cnt R) (fun _ _ => Nat.zero_le _) (mem_univ a)
    simp only [tally, cnt, mn]
    by_cases ha : a = s.1
    · subst ha
      simp only [Function.update_self, ite_true, tick]
      rw [dite_eq_left (by omega)]
      refine ⟨by simp [h1], ?_⟩
      rw [← h2, ← h1]
      simp only [mean, new]
      cases s.2 <;> simp <;> field_simp <;> ring
    · simp only [Function.update_of_ne ha, ha, ite_false, add_zero]
      exact ⟨h1, h2⟩

/-- **The exact counts lose nothing**, with `((N + 1) (N + 2) / 2) ^ d` values. -/
theorem tally_enough (N : ℕ) : 2 ^ Fintype.card A * Fintype.card (A → Tally N) = ((N + 1) * (N + 2)) ^ Fintype.card A ∧ ∃ act : ℕ → (A → Tally N) → A,
    best arms N ([] : List (A × Bool)) = earn arms (fun n R => act n (tally R)) N [] := by
  refine ⟨by rw [Fintype.card_fun, ← mul_pow, tally_card], ?_⟩
  have ex : ∀ n (μ : A → Tally N), ∃ a, ∀ b, W n (fun a => mean (μ a)) (fun a => (μ a).1) b ≤ W n (fun a => mean (μ a)) (fun a => (μ a).1) a := fun n μ => by
    obtain ⟨a, -, ha⟩ := exists_max_image univ (W n (fun a => mean (μ a)) (fun a => ((μ a).1 : ℕ))) univ_nonempty
    exact ⟨a, fun b => ha b (mem_univ b)⟩
  choose act hact using ex
  refine ⟨act, le_antisymm ?_ (earn_best N _)⟩
  have h := given (L := arms (A := A)) (π := fun n R => act n (tally R)) (N := N) (h₀ := []) (e := fun _ _ => 0) (fun n R hR b => by
    have len := way_len (fun _ _ _ => rfl) hR
    have is := tally_is (N := N) R (by omega)
    have hb := hact n (tally R) b
    rw [funext fun a => (is a).1, funext fun a => (is a).2] at hb
    rw [arms_worth, arms_worth]; linarith)
  rw [toll_const] at h
  simp at h; linarith

/-- **The bound of `arms_enough` never beats the exact counts.** Nobody loses more than `N` in `N` tries. Where its bound is below that, for any number `d` of arms, its memory has at least as many values an arm as they have. (The bound, not the memory: a rough one with fewer values can lose little.) -/
theorem no_use {M N d : ℕ} (hM : 0 < M) (hN : 0 < N) (hd : 0 < d) (h : (N : ℝ) * (N + 1) * (3 * d + N - 1) / (6 * M) < N) : Fintype.card (Tally N) ≤ M * (N + 1) := by
  have M0 : (0 : ℝ) < M := Nat.cast_pos.2 hM
  have N0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have d1 : (1 : ℝ) ≤ d := by exact_mod_cast hd
  rw [div_lt_iff₀ (by positivity)] at h
  have h1 : ((N : ℝ) + 1) * (N + 2) < 6 * M := by
    refine lt_of_mul_lt_mul_left (a := (N : ℝ)) (lt_of_le_of_lt ?_ h) N0.le
    rw [mul_assoc]; gcongr; linarith
  have h2 : (N + 1) * (N + 2) < 6 * M := by exact_mod_cast h1
  have h3 : N + 2 ≤ 2 * M := by
    rcases Nat.lt_or_ge N 2 with h | h
    · obtain rfl : N = 1 := by omega
      omega
    · nlinarith
  have := tally_card (N := N)
  nlinarith

/-- **The rounded write stops.** With `c` tries behind, `2 M ≤ c + 2`, neither a win nor a loss moves the mean out of its cell. -/
theorem stuck {M : ℕ} [NeZero M] (i : Fin M) {c : ℕ} (hc : 2 * M ≤ c + 2) (o : Bool) : cell M (new (mid i) c o) = i := by
  have M0 := M_pos (M := M)
  have c0 : (0 : ℝ) < c + 3 := by positivity
  have hc' : 2 * (M : ℝ) + 1 ≤ c + 3 := by have : 2 * (M : ℝ) ≤ c + 2 := by exact_mod_cast hc
                                           linarith
  obtain ⟨m0, m1⟩ := mid_mem i
  have e : new (mid i) c o - mid i = ((if o then 1 else 0) - mid i) / (c + 3) := by unfold new; field_simp; ring
  have near : |new (mid i) c o - mid i| ≤ 1 / (c + 3) := by
    rw [e, abs_div, abs_of_pos c0]
    refine div_le_div_of_nonneg_right (abs_le.2 ?_) c0.le
    split_ifs <;> constructor <;> linarith
  have lt : |new (mid i) c o * M - mid i * M| < 1 / 2 := by
    rw [← sub_mul, abs_mul, abs_of_pos M0]
    refine (mul_le_mul_of_nonneg_right near M0.le).trans_lt ?_
    rw [one_div, inv_mul_lt_iff₀ c0]; linarith
  have mi : mid i * M = (i : ℕ) + 1 / 2 := by unfold mid; field_simp
  rw [mi] at lt
  obtain ⟨a, b⟩ := abs_lt.1 lt
  have fl : ⌊new (mid i) c o * M⌋₊ = i := (Nat.floor_eq_iff (by have : (0 : ℝ) ≤ (i : ℕ) := Nat.cast_nonneg _
                                                                linarith)).2 ⟨by linarith, by linarith⟩
  exact Fin.ext (by simp only [cell, fl]; have := i.2; omega)
end Arms

/-- `first` met with equality: the kink is at `0`, the agent holds `0` and the statistic is `η`. -/
theorem kink_full (K η : ℝ) (hK : 0 ≤ K) (hη : 0 ≤ η) : let W : Bool → ℝ → ℝ := fun a z => if a then K / 2 * z else -(K / 2 * z)
    (∀ a b z z', |(W b z - W a z) - (W b z' - W a z')| ≤ K * |z - z'|) ∧ (∀ b, W b 0 ≤ W false 0) ∧ W true η - W false η = K * |η - 0| :=
  ⟨(kink K η hK hη).1, fun b => by cases b <;> simp, by rw [sub_zero, abs_of_nonneg hη]; simp; ring⟩

/-! ### How fast to fade -/

lemma geom_mono {q p : ℝ} (hq : 0 ≤ q) (h : q ≤ p) (t : ℕ) : ∑ i ∈ range t, q ^ i ≤ ∑ i ∈ range t, p ^ i := sum_le_sum fun i _ => pow_le_pow_left₀ hq h i

lemma rough_const (q G η : ℝ) : ∀ t, rough q (fun _ => G) (fun _ => η) t = (G + η) * ∑ i ∈ range t, q ^ i
  | 0 => by simp [rough]
  | t + 1 => by rw [rough, rough_const q G η t, sum_range_succ', pow_zero]; simp only [pow_succ, ← sum_mul]; ring

/-- **The world's own fade is the best in the worst case.** The world keeps the part `p` of what was and adds items up to `G`; `p = 1` is `forget_sum`. A memory that keeps `p` too is off by `η ∑ p ^ i` at most, for errors up to `η`. For any other part `q`, larger or smaller, there are items and errors that put it off by that much at least, if `η ≤ G`. -/
theorem own_fade {p G η : ℝ} (hp : 0 ≤ p) (hη : 0 ≤ η) (hG : η ≤ G) (t : ℕ) : (∀ g ε : ℕ → ℝ, (∀ t, |ε t| ≤ η) → |rough p g (fun _ => 0) t - rough p g ε t| ≤ η * ∑ i ∈ range t, p ^ i) ∧
    ∀ q, 0 ≤ q → ∃ g ε : ℕ → ℝ, (∀ t, |g t| ≤ G) ∧ (∀ t, |ε t| ≤ η) ∧ η * ∑ i ∈ range t, p ^ i ≤ |rough p g (fun _ => 0) t - rough q g ε t| := by
  have G0 := hη.trans hG
  refine ⟨fun g ε hε => ?_, fun q hq => ?_⟩
  · induction t with
    | zero => simp [rough]
    | succ t ih =>
      have e : rough p g (fun _ => 0) (t + 1) - rough p g ε (t + 1) = p * (rough p g (fun _ => 0) t - rough p g ε t) - ε t := by simp only [rough]; ring
      have s : ∑ i ∈ range (t + 1), p ^ i = 1 + p * ∑ i ∈ range t, p ^ i := by rw [sum_range_succ', mul_sum, pow_zero, add_comm]; congr 1; exact sum_congr rfl fun i _ => by ring
      rw [e, s]
      refine (abs_sub _ _).trans ?_
      rw [abs_mul, abs_of_nonneg hp]
      have := mul_le_mul_of_nonneg_left ih hp
      linarith [hε t]
  · rcases le_total q p with h | h
    · refine ⟨fun _ => G, fun _ => -η, fun _ => (abs_of_nonneg G0).le, fun _ => by rw [abs_neg, abs_of_nonneg hη], le_trans ?_ (le_abs_self _)⟩
      rw [rough_const, rough_const]
      nlinarith [mul_le_mul_of_nonneg_left (geom_mono hq h t) (sub_nonneg.2 hG)]
    · refine ⟨fun _ => G, fun _ => η, fun _ => (abs_of_nonneg G0).le, fun _ => (abs_of_nonneg hη).le, le_trans ?_ (neg_le_abs _)⟩
      rw [rough_const, rough_const]
      nlinarith [mul_le_mul_of_nonneg_left (geom_mono hp h t) G0, mul_le_mul_of_nonneg_left (geom_mono hp h t) hη]

section Mean
variable {Ω : Type*} [Fintype Ω]

/-- `t` items and `t` errors that aren't linked, in the mean over `ν`: they have mean squares `σ` and `ρ`, and all products of two have mean nought. -/
structure Unlinked (t : ℕ) (ν : Ω → ℝ) (g ε : ℕ → Ω → ℝ) (σ ρ : ℝ) : Prop where
  gg : ∀ i < t, ∀ j < t, ∑ ω, ν ω * (g i ω * g j ω) = if i = j then σ else 0
  ee : ∀ i < t, ∀ j < t, ∑ ω, ν ω * (ε i ω * ε j ω) = if i = j then ρ else 0
  ge : ∀ i < t, ∀ j < t, ∑ ω, ν ω * (g i ω * ε j ω) = 0

/-- A fair sign. -/
def sg (b : Bool) : ℝ := if b then 1 else -1

lemma coins {X : Type*} [Fintype X] [DecidableEq X] (x y : X) : ∑ ω : X → Bool, (1 / (Fintype.card (X → Bool) : ℝ)) * (sg (ω x) * sg (ω y)) = if x = y then 1 else 0 := by
  have c0 : (Fintype.card (X → Bool) : ℝ) ≠ 0 := Nat.cast_ne_zero.2 Fintype.card_ne_zero
  split_ifs with h
  · subst h
    have : ∀ b, sg b * sg b = 1 := fun b => by cases b <;> simp [sg]
    simp only [this, mul_one, sum_const, card_univ, nsmul_eq_mul]; field_simp
  · let f : (X → Bool) → (X → Bool) := fun ω => Function.update ω x (!ω x)
    have hf : Function.Involutive f := fun ω => by funext z; by_cases hz : z = x <;> simp [f, hz]
    have := Equiv.sum_comp (hf.toPerm f) fun ω : X → Bool => (1 / (Fintype.card (X → Bool) : ℝ)) * (sg (ω x) * sg (ω y))
    have e : ∀ ω, (1 / (Fintype.card (X → Bool) : ℝ)) * (sg (hf.toPerm f ω x) * sg (hf.toPerm f ω y)) = -((1 / (Fintype.card (X → Bool) : ℝ)) * (sg (ω x) * sg (ω y))) := fun ω => by
      have a : hf.toPerm f ω x = !ω x := by simp [f]
      have b : hf.toPerm f ω y = ω y := by simp [f, Ne.symm h]
      rw [a, b]; cases ω x <;> cases ω y <;> simp [sg]
    simp only [e, sum_neg_distrib] at this
    linarith

/-- There are such: a coin for each item and each error, items `±G`, errors `±η`. -/
theorem unlinked_coins (t : ℕ) (G η : ℝ) : Unlinked (Ω := Bool × Fin t → Bool) t (fun _ => 1 / (Fintype.card (Bool × Fin t → Bool) : ℝ)) (fun i ω => if h : i < t then G * sg (ω (true, ⟨i, h⟩)) else 0) (fun i ω => if h : i < t then η * sg (ω (false, ⟨i, h⟩)) else 0) (G ^ 2) (η ^ 2) := by
  have key : ∀ (x y : Bool × Fin t) (a b : ℝ), ∑ ω : Bool × Fin t → Bool, (1 / (Fintype.card (Bool × Fin t → Bool) : ℝ)) * (a * sg (ω x) * (b * sg (ω y))) = a * b * if x = y then 1 else 0 := fun x y a b => by
    rw [← coins, mul_sum]; exact sum_congr rfl fun ω _ => by ring
  constructor <;> intro i hi j hj <;> simp only [dite_eq_left hi, dite_eq_left hj, key, Prod.mk.injEq, Fin.mk.injEq]
  · split_ifs <;> simp_all; ring
  · split_ifs <;> simp_all; ring
  · simp

variable {t : ℕ} {ν : Ω → ℝ} {g ε : ℕ → Ω → ℝ} {σ ρ : ℝ}

lemma squares (h : Unlinked t ν g ε σ ρ) (c b : ℕ → ℝ) : ∀ n ≤ t, ∑ ω, ν ω * (∑ i ∈ range n, (c i * g i ω - b i * ε i ω)) ^ 2 = ∑ i ∈ range n, (c i ^ 2 * σ + b i ^ 2 * ρ)
  | 0, _ => by simp
  | n + 1, hn => by
    have hn' : n < t := hn
    have x : ∑ ω, ν ω * ((∑ i ∈ range n, (c i * g i ω - b i * ε i ω)) * (c n * g n ω - b n * ε n ω)) = 0 := by
      have : ∀ ω, ν ω * ((∑ i ∈ range n, (c i * g i ω - b i * ε i ω)) * (c n * g n ω - b n * ε n ω)) = ∑ i ∈ range n, (c i * c n * (ν ω * (g i ω * g n ω)) - c i * b n * (ν ω * (g i ω * ε n ω)) - b i * c n * (ν ω * (g n ω * ε i ω)) + b i * b n * (ν ω * (ε i ω * ε n ω))) := fun ω => by
        rw [sum_mul, mul_sum]; exact sum_congr rfl fun i _ => by ring
      simp only [this]
      rw [sum_comm]
      refine sum_eq_zero fun i hi => ?_
      have lt := mem_range.1 hi
      have hi' : i < t := lt.trans hn'
      simp only [sum_add_distrib, sum_sub_distrib, ← mul_sum, h.gg i hi' n hn', h.ee i hi' n hn', h.ge i hi' n hn', h.ge n hn' i hi', lt.ne, ite_false]; ring
    have y : ∑ ω, ν ω * (c n * g n ω - b n * ε n ω) ^ 2 = c n ^ 2 * σ + b n ^ 2 * ρ := by
      have : ∀ ω, ν ω * (c n * g n ω - b n * ε n ω) ^ 2 = c n ^ 2 * (ν ω * (g n ω * g n ω)) - 2 * c n * b n * (ν ω * (g n ω * ε n ω)) + b n ^ 2 * (ν ω * (ε n ω * ε n ω)) := fun ω => by ring
      simp only [this, sum_add_distrib, sum_sub_distrib, ← mul_sum, h.gg n hn' n hn', h.ee n hn' n hn', h.ge n hn' n hn', ite_true]; ring
    rw [sum_range_succ, ← squares h c b n hn'.le, ← y, ← sum_add_distrib]
    have z : ∀ ω, ν ω * (∑ i ∈ range (n + 1), (c i * g i ω - b i * ε i ω)) ^ 2 = ν ω * (∑ i ∈ range n, (c i * g i ω - b i * ε i ω)) ^ 2 + ν ω * (c n * g n ω - b n * ε n ω) ^ 2 + 2 * (ν ω * ((∑ i ∈ range n, (c i * g i ω - b i * ε i ω)) * (c n * g n ω - b n * ε n ω))) := fun ω => by rw [sum_range_succ]; ring
    simp only [z]; rw [sum_add_distrib, ← mul_sum, x]; ring

lemma rough_sum (q : ℝ) (g ε : ℕ → ℝ) : ∀ t, rough q g ε t = ∑ i ∈ range t, q ^ (t - 1 - i) * (g i + ε i)
  | 0 => by simp [rough]
  | t + 1 => by
    rw [rough, rough_sum q g ε t, sum_range_succ, mul_sum]
    simp only [Nat.add_sub_cancel, Nat.sub_self, pow_zero, one_mul]
    rw [add_assoc]; congr 1
    refine sum_congr rfl fun i hi => ?_
    have := mem_range.1 hi
    rw [show t - i = (t - 1 - i) + 1 by omega, pow_succ]; ring

/-- How far off in mean square: the world keeps the part `p`, the memory `q`, and is read times `a`. -/
theorem mean_off (h : Unlinked t ν g ε σ ρ) (p q a : ℝ) : ∑ ω, ν ω * (rough p (fun i => g i ω) (fun _ => 0) t - a * rough q (fun i => g i ω) (fun i => ε i ω) t) ^ 2 = ∑ k ∈ range t, ((p ^ k - a * q ^ k) ^ 2 * σ + (a * q ^ k) ^ 2 * ρ) := by
  rw [← sum_range_reflect, ← squares h _ _ t le_rfl]
  refine sum_congr rfl fun ω _ => ?_
  rw [rough_sum, rough_sum, mul_sum, ← sum_sub_distrib]
  congr 2; exact sum_congr rfl fun i _ => by ring

/-- **In the mean some fading always pays**, for a sum of two items or more that is read as it stands: there is a `q < 1` that is off by less than `q = 1`, however small the errors. -/
theorem fade_pays (h : Unlinked t ν g ε σ ρ) (hσ : 0 ≤ σ) (hρ : 0 < ρ) (ht : 2 ≤ t) : ∃ q, 0 < q ∧ q < 1 ∧ ∑ ω, ν ω * (∑ i ∈ range t, g i ω - rough q (fun i => g i ω) (fun i => ε i ω) t) ^ 2 < ∑ ω, ν ω * (∑ i ∈ range t, g i ω - rough 1 (fun i => g i ω) (fun i => ε i ω) t) ^ 2 := by
  have one : ∀ ω, ∑ i ∈ range t, g i ω = rough 1 (fun i => g i ω) (fun _ => 0) t := fun ω => by rw [rough_sum]; simp
  have off : ∀ q, ∑ ω, ν ω * (∑ i ∈ range t, g i ω - rough q (fun i => g i ω) (fun i => ε i ω) t) ^ 2 = ∑ k ∈ range t, ((1 - q ^ k) ^ 2 * σ + (q ^ k) ^ 2 * ρ) := fun q => by
    simpa [one] using mean_off h 1 q 1
  set T : ℝ := ∑ k ∈ range t, (k : ℝ) ^ 2 with hT
  have T0 : 0 ≤ T := sum_nonneg fun _ _ => sq_nonneg _
  let x := ρ / (2 * (σ * T + ρ))
  have den : 0 < σ * T + ρ := by positivity
  have x0 : 0 < x := by positivity
  have x1 : x ≤ 1 / 2 := by rw [div_le_iff₀ (by positivity)]; nlinarith [mul_nonneg hσ T0]
  have xT : x * (σ * T) < ρ := by
    have : x * (σ * T + ρ) = ρ / 2 := by simp only [x]; field_simp
    nlinarith [mul_pos x0 hρ]
  refine ⟨1 - x, by linarith, by linarith, ?_⟩
  rw [off, off]
  have term : ∀ k ∈ range t, (1 - (1 - x) ^ k) ^ 2 * σ + ((1 - x) ^ k) ^ 2 * ρ ≤ (k : ℝ) ^ 2 * (x ^ 2 * σ) + (ρ - if k = 1 then x * ρ else 0) := fun k _ => by
    have b1 : 1 - k * x ≤ (1 - x) ^ k := by have := one_add_mul_le_pow (a := -x) (by linarith) k; rw [← sub_eq_add_neg] at this; linarith
    have b2 : (1 - x) ^ k ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    have b0 : 0 ≤ (1 - x) ^ k := pow_nonneg (by linarith) k
    have c1 : (1 - (1 - x) ^ k) ^ 2 ≤ (k * x) ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
    have c2 := mul_le_mul_of_nonneg_right c1 hσ
    have c3 : ((1 - x) ^ k) ^ 2 * ρ ≤ ρ - if k = 1 then x * ρ else 0 := by
      split_ifs with hk
      · subst hk; nlinarith [mul_nonneg x0.le (by linarith : 0 ≤ 1 - x), mul_pos x0 hρ]
      · nlinarith [pow_le_one₀ (n := 2) b0 b2]
    calc _ ≤ (k * x) ^ 2 * σ + (ρ - if k = 1 then x * ρ else 0) := add_le_add c2 c3
      _ = _ := by ring
  refine (sum_le_sum term).trans_lt ?_
  rw [sum_add_distrib, ← sum_mul, sum_sub_distrib, sum_ite_eq', ite_eq_left (mem_range.2 (by omega))]
  simp only [one_pow, sub_self, one_mul]
  norm_num
  nlinarith [mul_pos x0 (sub_pos.2 xT)]

/-- **With a reader that scales, the world's own fade is the best in the mean too.** `a = σ / (σ + ρ)` and `q = p` are off by no more than any other `a` and `q`. -/
theorem mean_own (h : Unlinked t ν g ε σ ρ) (hσ : 0 ≤ σ) (hρ : 0 < ρ) (p q a : ℝ) : ∑ ω, ν ω * (rough p (fun i => g i ω) (fun _ => 0) t - σ / (σ + ρ) * rough p (fun i => g i ω) (fun i => ε i ω) t) ^ 2 ≤ ∑ ω, ν ω * (rough p (fun i => g i ω) (fun _ => 0) t - a * rough q (fun i => g i ω) (fun i => ε i ω) t) ^ 2 := by
  rw [mean_off h, mean_off h]
  refine sum_le_sum fun k _ => ?_
  have s0 : 0 < σ + ρ := by positivity
  generalize p ^ k = x; generalize a * q ^ k = y
  have e : (x - σ / (σ + ρ) * x) ^ 2 * σ + (σ / (σ + ρ) * x) ^ 2 * ρ = (x - y) ^ 2 * σ + y ^ 2 * ρ - (σ + ρ) * (y - σ / (σ + ρ) * x) ^ 2 := by field_simp; ring
  rw [e]; linarith [mul_nonneg s0.le (sq_nonneg (y - σ / (σ + ρ) * x))]
end Mean

end UntilWrongSmooth
end Bamdp

#print axioms Bamdp.UntilWrongSmooth.tally_enough
#print axioms Bamdp.UntilWrongSmooth.no_use
#print axioms Bamdp.UntilWrongSmooth.stuck
#print axioms Bamdp.UntilWrongSmooth.kink_full
#print axioms Bamdp.UntilWrongSmooth.own_fade
#print axioms Bamdp.UntilWrongSmooth.fade_pays
#print axioms Bamdp.UntilWrongSmooth.mean_own
#print axioms Bamdp.UntilWrongSmooth.unlinked_coins
