import BamdpFar
import BamdpLoops

/-!
# The claim cut by length: the mean pay of the next `m` acts, put together from two halves

`S t m`: what is claimed at moment `t` of one life as the mean pay of the `m` acts from there on. `S t 1` is the pay; a claim over `2 m` is the mean of the claim over the first `m` and of the one read `m` acts later.

**Pinned.**
* `lived_pins`, `one_by_one`: at every stretch that was lived there is one solution, the mean of what came. Halves pin the lengths `2^k` only, cutting off one act at a time all lengths, and to the same.
* `tree_pins`: so too over all histories, if the equation holds in the mean at each, with chance and for a learner that learns, against `any_policy` (review/history). It is the length 1 that pins, not the halving: single steps whose length counts down to 0 do it as well (`end_pins`).
* `open_end`: a stretch that reaches past what was lived can be claimed at any worth, with every equation fulfilled at every place and length. `no_stretch`: in the first half of a life no stretch as long as the life left has been lived.

**Errors.** `e` is by how much each equation may fail.
* `halves_error`, `halves_tight`: halves, `e` in the mean: `k e` at length `2^k`, and it can be that much.
* `links_error`: single links of totals, `e` a pay: `m e` in the total, so `e` in the mean. In units of pay the links are better by `log₂ m`.
* `single_error`: single steps with claims as means, `e` in the mean: `m e / 2` and more. So what the halves buy is that a claim as large as one pay need only be right to `1 / log₂ m` of the aim, not to `1 / m`.
* `luck`: errors of the halves that are each their own add up to at most twice the square of one, at any length. For links of totals it is that square over `m`, in the mean (by hand). So here too the links are better in units of pay.

**Acts.**
* `halves_rank`, `halves_wrong`: two acts that differ by `A` in all over `m = 2^k` acts are sorted rightly if `2 k e m < A`; at `A < 2 k e m` they need not be. `links_rank`, `links_wrong`: for links the same with `2 m e` in place of it. Either way the errors have to be under `A / m`.
* `short_enough`: once two acts' lives pay alike, their total difference is the same at all longer lengths. `lasting`: a lesson that stays is another matter, its share of the mean doesn't fade with the length.

**What a state that writes along its doubt gets from it.**
* `same_key`: if the keys already say that lengths add up, the equation has the key 0 and writes nothing.
* `known_row`: an equation that is put together from ones already written is known up to their noise, if some weights fit them exactly. In totals the doubt at the halving to `2 m` is at most `2 m v`, so in the mean `v / (2 m)`; it goes to 0 with `v`.

**Learning.**
* `split`: for the learner's own acts, whatever it learns, the equation is right at any cut, if the second part is read at the history as it then is and with the act taken there. `lesson`: so what an act teaches is in it, up to that length, together with what else it changed.
* `later_cut`: but the rest is then read after `m` acts of luck, where a link reads it after one. What could be told of the rest from the next moment it takes for luck. (Only the rest is compared; a link's target also moves with the first pay.)
* `not_best`: it is wrong for *best* acts. With each half claimed at its best, and the second read where the lived acts led, a life of 4 acts is claimed at 3 where 2 is the most.

What would make it empty.
* `lived_pins` speaks of a function that may be anything. Beyond lived stretches only likeness between moments and between lengths says anything, and that is in the keys.
* All claims are of the acts as taken. If later acts were poor, so is the claim (`FarAct.stale`).
* `halves_wrong` lets errors be all of one sign for one act and of the other for the other. Errors that both acts share don't count.

Not new: claims by length are fixed-horizon TD (De Asis, Chan, Pitis, Sutton, Graves 2020); parts by time scale are TD(Δ) (Romoff and others 2019); halving with `log₂` levels of error is known for reaching goals (Park, Oberai, Atreya, Levine, Transitive RL, 2025).
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace FarHalves
open Finset LifeList Far Gaussian

/-- All pay from `t` on, over `m` acts. -/
def total (r : ℕ → ℝ) (t m : ℕ) : ℝ := ∑ i ∈ range m, r (t + i)

lemma total_add (r : ℕ → ℝ) (t i j : ℕ) : total r t (i + j) = total r t i + total r (t + i) j := by
  simp only [total, sum_range_add, add_assoc]

/-! ### Errors of halves -/

/-- **Each halving adds its error once.** Lengths `2^k`, within what was lived. -/
theorem halves_error {S : ℕ → ℕ → ℝ} {r : ℕ → ℝ} {N : ℕ} {e : ℝ} (one : ∀ t < N, S t 1 = r t)
    (half : ∀ k t, t + 2 ^ (k + 1) ≤ N → |S t (2 ^ (k + 1)) - (S t (2 ^ k) + S (t + 2 ^ k) (2 ^ k)) / 2| ≤ e) :
    ∀ k t : ℕ, t + 2 ^ k ≤ N → |S t (2 ^ k) - total r t (2 ^ k) / 2 ^ k| ≤ k * e
  | 0, t, h => by simp [total, one t (by simpa using h)]
  | k + 1, t, h => by
    have h2 : (2:ℕ) ^ (k + 1) = 2 ^ k + 2 ^ k := by ring
    have h3 := Nat.two_pow_pos k
    have a := abs_le.1 (halves_error one half k t (by omega))
    have b := abs_le.1 (halves_error one half k (t + 2 ^ k) (by omega))
    have c := abs_le.1 (half k t h)
    have hp : (0:ℝ) < 2 ^ k := by positivity
    have g : total r t (2 ^ (k + 1)) / 2 ^ (k + 1) = (total r t (2 ^ k) / 2 ^ k + total r (t + 2 ^ k) (2 ^ k) / 2 ^ k) / 2 := by
      rw [h2, total_add]; field_simp; ring
    rw [g, abs_le]; push_cast
    constructor <;> linarith [a.1, a.2, b.1, b.2, c.1, c.2]

/-- **Pinned at every stretch lived.** -/
theorem lived_pins {S : ℕ → ℕ → ℝ} {r : ℕ → ℝ} {N : ℕ} (one : ∀ t < N, S t 1 = r t)
    (half : ∀ k t, t + 2 ^ (k + 1) ≤ N → S t (2 ^ (k + 1)) = (S t (2 ^ k) + S (t + 2 ^ k) (2 ^ k)) / 2) {k t : ℕ} (h : t + 2 ^ k ≤ N) : S t (2 ^ k) = total r t (2 ^ k) / 2 ^ k := by
  have := halves_error (e := 0) one (fun k t h => by rw [half k t h]; simp) k t h
  rw [mul_zero] at this; exact sub_eq_zero.1 (abs_nonpos_iff.1 this)

/-- **One act at a time pins the same**, at every length, and then any cut holds. -/
theorem one_by_one {S : ℕ → ℕ → ℝ} {r : ℕ → ℝ} {N : ℕ} (one : ∀ t < N, S t 1 = r t)
    (step : ∀ m t, 0 < m → t + (m + 1) ≤ N → ((m + 1 : ℕ):ℝ) * S t (m + 1) = S t 1 + m * S (t + 1) m) :
    (∀ m t, 0 < m → t + m ≤ N → (m:ℝ) * S t m = total r t m) ∧ ∀ i j t, 0 < i → 0 < j → t + (i + j) ≤ N → ((i + j : ℕ):ℝ) * S t (i + j) = i * S t i + j * S (t + i) j := by
  have all : ∀ m t, 0 < m → t + m ≤ N → (m:ℝ) * S t m = total r t m := fun m => by
    induction m with
    | zero => intro _ h; exact absurd h (lt_irrefl _)
    | succ m ih =>
      intro t _ h
      rcases Nat.eq_zero_or_pos m with rfl | hm
      · simp [total, one t (by omega)]
      · rw [step m t hm h, ih (t + 1) hm (by omega), one t (by omega), add_comm m 1, total_add]; simp [total]
  exact ⟨all, fun i j t hi hj h => by rw [all _ t (by omega) h, all i t hi (by omega), all j (t + i) hj (by omega), total_add]⟩

/-- It can be that much, all pays being 0. -/
theorem halves_tight (e : ℝ) : ∃ S : ℕ → ℕ → ℝ, (∀ t, S t 1 = 0) ∧ (∀ k t, S t (2 ^ (k + 1)) - (S t (2 ^ k) + S (t + 2 ^ k) (2 ^ k)) / 2 = e) ∧ ∀ k t : ℕ, S t (2 ^ k) = k * e :=
  ⟨fun _ m => Nat.log 2 m * e, fun _ => by simp, fun k t => by simp only [Nat.log_pow one_lt_two]; push_cast; ring, fun k t => by simp only [Nat.log_pow one_lt_two]⟩

/-- Links of totals, each off by at most `e` pays: the total is off by `m e`, the mean by `e`. -/
theorem links_error {C : ℕ → ℕ → ℝ} {r : ℕ → ℝ} {e : ℝ} (none : ∀ t, C t 0 = 0) : ∀ m t, (∀ i < m, |C (t + i) (m - i) - (r (t + i) + C (t + i + 1) (m - i - 1))| ≤ e) → |C t m - total r t m| ≤ m * e
  | 0, t, _ => by simp [none, total]
  | m + 1, t, h => by
    have a := abs_le.1 (h 0 (by omega))
    have b := abs_le.1 (links_error none m (t + 1) fun i hi => by
      have := h (i + 1) (by omega)
      rwa [show t + (i + 1) = t + 1 + i by ring, show m + 1 - (i + 1) = m - i by omega] at this)
    simp only [add_zero, Nat.sub_zero, Nat.add_sub_cancel] at a
    rw [add_comm m 1, total_add, add_comm 1 m, show total r t 1 = r t by simp [total], abs_le]; push_cast
    constructor <;> linarith [a.1, a.2, b.1, b.2]

/-- Single steps with claims as means, each off by `e` in the mean, can be off by `e (m + 1) / 2 - e / m`. -/
theorem single_error (e : ℝ) : ∃ S : ℕ → ℕ → ℝ, (∀ t, S t 1 = 0) ∧ (∀ m t, 0 < m → S t (m + 1) - (0 + m * S (t + 1) m) / ((m + 1 : ℕ):ℝ) = e) ∧ ∀ m t, 0 < m → S t m = e * ((m + 1) / 2 - 1 / m) := by
  refine ⟨fun _ m => e * ((m + 1) / 2 - 1 / m), fun _ => by norm_num, fun m t hm => ?_, fun _ _ _ => rfl⟩
  have : (0:ℝ) < m := Nat.cast_pos.2 hm
  push_cast; field_simp; ring

section Luck
variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- What the claim of length `2^k` at `t` is off by, if halving `k` at `t` fails by `z k t`. -/
noncomputable def off (z : ℕ → ℕ → F) : ℕ → ℕ → F
  | 0, t => z 0 t
  | k + 1, t => (1 / 2 : ℝ) • (off z k t + off z k (t + 2 ^ k)) + z (k + 1) t

/-- **Errors that are each their own don't pile up.** If all `z` have the square `s` and none foretells another, the square of the error is `s (2 - 1 / 2^k)`. -/
theorem luck {z : ℕ → ℕ → F} {s : ℝ} (size : ∀ k t, inner ℝ (z k t) (z k t) = s) (own : ∀ k t k' t', (k, t) ≠ (k', t') → inner ℝ (z k t) (z k' t') = 0) (k t : ℕ) : ‖off z k t‖ ^ 2 = s * (2 - 1 / 2 ^ k) := by
  have far : ∀ k t l x, (k < l ∨ x < t ∨ t + 2 ^ k ≤ x) → inner ℝ (off z k t) (z l x) = 0 := fun k => by
    induction k with
    | zero => intro t l x h; exact own _ _ _ _ fun g => by simp only [Prod.mk.injEq] at g; simp at h; omega
    | succ k ih =>
      intro t l x h
      have h2 : (2:ℕ) ^ (k + 1) = 2 ^ k + 2 ^ k := by ring
      rw [off, inner_add_left, real_inner_smul_left, inner_add_left, ih t l x (by omega), ih (t + 2 ^ k) l x (by omega), own _ _ _ _ fun g => by simp only [Prod.mk.injEq] at g; have := Nat.pos_of_ne_zero (pow_ne_zero (k + 1) two_ne_zero); omega]
      norm_num
  have apart : ∀ k' k t t', t + 2 ^ k ≤ t' → inner ℝ (off z k t) (off z k' t') = 0 := fun k' => by
    induction k' with
    | zero => intro k t t' h; exact far _ _ _ _ (by right; right; exact h)
    | succ k' ih =>
      intro k t t' h
      rw [off, inner_add_right, real_inner_smul_right, inner_add_right, ih k t t' h, ih k t _ (h.trans (Nat.le_add_right _ _)), far _ _ _ _ (by right; right; exact h)]; norm_num
  induction k generalizing t with
  | zero => rw [off, ← real_inner_self_eq_norm_sq, size]; norm_num
  | succ k ih =>
    have a := ih t
    have b := ih (t + 2 ^ k)
    rw [← real_inner_self_eq_norm_sq] at a b ⊢
    rw [off, inner_add_left, inner_add_right, inner_add_right, real_inner_smul_left, real_inner_smul_left, real_inner_smul_right, real_inner_smul_right, inner_add_left, inner_add_right, inner_add_right, inner_add_left, a, b,
      real_inner_comm (off z k t) (off z k (t + 2 ^ k)), apart k k t _ le_rfl, inner_add_right, real_inner_comm (off z k t) (z (k + 1) t), real_inner_comm (off z k (t + 2 ^ k)) (z (k + 1) t), far _ _ _ _ (.inl k.lt_succ_self), far _ _ _ _ (.inl k.lt_succ_self), size]
    field_simp; ring
end Luck

/-! ### Past what was lived -/

/-- **Open past the end.** `N` acts lived. At any moment and any length that reaches past them, any claim `c` fulfils all equations: every cut at every moment and length, and all pays that came. -/
theorem open_end (r : ℕ → ℝ) {N t n : ℕ} (ht : t ≤ N) (hn : N < t + n) (c : ℝ) : ∃ S : ℕ → ℕ → ℝ, (∀ s < N, S s 1 = r s) ∧ (∀ s i j, 0 < i → 0 < j → ((i + j : ℕ):ℝ) * S s (i + j) = i * S s i + j * S (s + i) j) ∧ S t n = c := by
  have hn0 : (0:ℝ) < n := Nat.cast_pos.2 (by omega)
  let base : ℕ → ℝ := fun s => if s < N then r s else 0
  let x : ℝ := n * c - total base t n
  let r' : ℕ → ℝ := fun s => base s + if s = N then x else 0
  have e : total r' t n = n * c := by
    have h : ∑ i ∈ range n, (if t + i = N then x else 0) = x := by
      rw [sum_eq_single (N - t) (fun i _ hi => ite_eq_right (by omega)) (fun h => absurd (mem_range.2 (by omega)) h), ite_eq_left (by omega)]
    have e1 : total r' t n = total base t n + x := by simp only [total, r', sum_add_distrib]; rw [h]
    rw [e1]; ring
  have cancel : ∀ s m : ℕ, 0 < m → (m:ℝ) * (total r' s m / m) = total r' s m := fun s m hm => mul_div_cancel₀ _ (Nat.cast_pos.2 hm).ne'
  refine ⟨fun s m => total r' s m / m, fun s hs => ?_, fun s i j hi hj => ?_, ?_⟩
  · simp [total, r', base, hs, hs.ne]
  · rw [cancel _ _ (by omega), cancel _ _ hi, cancel _ _ hj, total_add]
  · change total r' t n / n = c
    rw [e]; field_simp

/-- After `t` of `N` acts, a stretch as long as what is left has been lived only if half the life is over. -/
theorem no_stretch {N t : ℕ} (ht : t ≤ N) : (∃ s, s + (N - t) ≤ t) ↔ N ≤ 2 * t := ⟨fun ⟨s, h⟩ => by omega, fun h => ⟨0, by omega⟩⟩

/-! ### Which act is better -/

/-- **Sorted rightly if errors are under the difference over the length.** -/
theorem halves_rank {S S' : ℕ → ℕ → ℝ} {r r' : ℕ → ℝ} {e A : ℝ} (one : ∀ t, S t 1 = r t) (one' : ∀ t, S' t 1 = r' t)
    (half : ∀ k t, |S t (2 ^ (k + 1)) - (S t (2 ^ k) + S (t + 2 ^ k) (2 ^ k)) / 2| ≤ e) (half' : ∀ k t, |S' t (2 ^ (k + 1)) - (S' t (2 ^ k) + S' (t + 2 ^ k) (2 ^ k)) / 2| ≤ e)
    {k : ℕ} (diff : total r 0 (2 ^ k) - total r' 0 (2 ^ k) = A) (small : 2 * k * e * 2 ^ k < A) : S' 0 (2 ^ k) < S 0 (2 ^ k) := by
  have a := abs_le.1 (halves_error (N := 2 ^ k) (fun t _ => one t) (fun k t _ => half k t) k 0 (by omega))
  have b := abs_le.1 (halves_error (N := 2 ^ k) (fun t _ => one' t) (fun k t _ => half' k t) k 0 (by omega))
  have hp : (0:ℝ) < 2 ^ k := by positivity
  have c : 2 * k * e < total r 0 (2 ^ k) / 2 ^ k - total r' 0 (2 ^ k) / 2 ^ k := by rw [← sub_div, diff, lt_div_iff₀ hp]; exact small
  linarith [a.1, b.2]

/-- **And not else.** Any two lives; if `A` is less than that, claims that fail no halving by more than `e`, with all pays right, sort them wrongly. -/
theorem halves_wrong (r r' : ℕ → ℝ) {e A : ℝ} {k : ℕ} (he : 0 ≤ e) (pos : 0 < A) (diff : total r 0 (2 ^ k) - total r' 0 (2 ^ k) = A) (large : A < 2 * k * e * 2 ^ k) :
    ∃ S S' : ℕ → ℕ → ℝ, (∀ t, S t 1 = r t) ∧ (∀ t, S' t 1 = r' t) ∧ (∀ k t, |S t (2 ^ (k + 1)) - (S t (2 ^ k) + S (t + 2 ^ k) (2 ^ k)) / 2| ≤ e) ∧ (∀ k t, |S' t (2 ^ (k + 1)) - (S' t (2 ^ k) + S' (t + 2 ^ k) (2 ^ k)) / 2| ≤ e) ∧
      total r' 0 (2 ^ k) < total r 0 (2 ^ k) ∧ S 0 (2 ^ k) < S' 0 (2 ^ k) := by
  have g : ∀ (r : ℕ → ℝ) (b : ℝ) k t, total r t (2 ^ (k + 1)) / ((2 ^ (k + 1) : ℕ):ℝ) + ((Nat.log 2 (2 ^ (k + 1)) : ℕ):ℝ) * b - ((total r t (2 ^ k) / ((2 ^ k : ℕ):ℝ) + ((Nat.log 2 (2 ^ k) : ℕ):ℝ) * b) + (total r (t + 2 ^ k) (2 ^ k) / ((2 ^ k : ℕ):ℝ) + ((Nat.log 2 (2 ^ k) : ℕ):ℝ) * b)) / 2 = b := fun r b k t => by
    rw [show total r t (2 ^ (k + 1)) = total r t (2 ^ k) + total r (t + 2 ^ k) (2 ^ k) by rw [show (2:ℕ) ^ (k + 1) = 2 ^ k + 2 ^ k by ring, total_add], Nat.log_pow one_lt_two, Nat.log_pow one_lt_two]
    push_cast; field_simp; ring
  refine ⟨fun t m => total r t m / m + (Nat.log 2 m : ℕ) * (-e), fun t m => total r' t m / m + (Nat.log 2 m : ℕ) * e, fun t => by simp [total], fun t => by simp [total], fun k t => ?_, fun k t => ?_, by linarith, ?_⟩
  · dsimp only; rw [g, abs_neg, abs_of_nonneg he]
  · dsimp only; rw [g, abs_of_nonneg he]
  · have hp : (0:ℝ) < 2 ^ k := by positivity
    have c : total r 0 (2 ^ k) / 2 ^ k - total r' 0 (2 ^ k) / 2 ^ k < 2 * k * e := by rw [← sub_div, diff, div_lt_iff₀ hp]; exact large
    dsimp only; rw [Nat.log_pow one_lt_two]; push_cast; linarith

/-- Links of totals, `e` pays each. -/
theorem links_rank {C C' : ℕ → ℕ → ℝ} {r r' : ℕ → ℝ} {e A : ℝ} {m : ℕ} (none : ∀ t, C t 0 = 0) (none' : ∀ t, C' t 0 = 0) (link : ∀ t m, |C t (m + 1) - (r t + C (t + 1) m)| ≤ e) (link' : ∀ t m, |C' t (m + 1) - (r' t + C' (t + 1) m)| ≤ e)
    (diff : total r 0 m - total r' 0 m = A) (small : 2 * m * e < A) : C' 0 m < C 0 m := by
  have go : ∀ {C : ℕ → ℕ → ℝ} {r : ℕ → ℝ}, (∀ t, C t 0 = 0) → (∀ t m, |C t (m + 1) - (r t + C (t + 1) m)| ≤ e) → |C 0 m - total r 0 m| ≤ m * e := fun h0 h => links_error h0 m 0 fun i hi => by
    have := h (0 + i) (m - i - 1); rwa [Nat.sub_add_cancel (by omega)] at this
  have a := abs_le.1 (go none link)
  have b := abs_le.1 (go none' link')
  linarith [a.1, b.2]

/-- And not else. -/
theorem links_wrong (r r' : ℕ → ℝ) {e A : ℝ} {m : ℕ} (he : 0 ≤ e) (pos : 0 < A) (diff : total r 0 m - total r' 0 m = A) (large : A < 2 * m * e) :
    ∃ C C' : ℕ → ℕ → ℝ, (∀ t, C t 0 = 0) ∧ (∀ t, C' t 0 = 0) ∧ (∀ t m, |C t (m + 1) - (r t + C (t + 1) m)| ≤ e) ∧ (∀ t m, |C' t (m + 1) - (r' t + C' (t + 1) m)| ≤ e) ∧ total r' 0 m < total r 0 m ∧ C 0 m < C' 0 m := by
  have g : ∀ (r : ℕ → ℝ) (b : ℝ) t m, total r t (m + 1) + ((m + 1 : ℕ):ℝ) * b - (r t + (total r (t + 1) m + m * b)) = b := fun r b t m => by
    rw [add_comm m 1, total_add, show total r t 1 = r t by simp [total]]; push_cast; ring
  refine ⟨fun t m => total r t m + m * (-e), fun t m => total r' t m + m * e, fun t => by simp [total], fun t => by simp [total], fun t m => ?_, fun t m => ?_, by linarith, by linarith⟩
  · dsimp only; rw [g, abs_neg, abs_of_nonneg he]
  · dsimp only; rw [g, abs_of_nonneg he]

/-- **The shortest length that holds all of the difference is as good as any longer one**, and shows it `n / τ` times as large in the mean. -/
theorem short_enough {r r' : ℕ → ℝ} {τ : ℕ} (alike : ∀ t, τ ≤ t → r t = r' t) {n : ℕ} (h : τ ≤ n) : total r 0 n - total r' 0 n = total r 0 τ - total r' 0 τ := by
  obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le h
  have : total r (0 + τ) j = total r' (0 + τ) j := sum_congr rfl fun i _ => alike _ (by omega)
  rw [total_add, total_add, this]; ring

/-- **What lasts doesn't fade in the mean.** If the one life pays `ρ` an act more from act `τ` on, as after a lesson that stays, the total difference grows by `ρ` an act, so the difference of the means goes to `ρ` and not to 0. -/
theorem lasting {r r' : ℕ → ℝ} {τ : ℕ} {ρ : ℝ} (more : ∀ t, τ ≤ t → r t = r' t + ρ) (j : ℕ) : total r 0 (τ + j) - total r' 0 (τ + j) = total r 0 τ - total r' 0 τ + j * ρ := by
  have : total r (0 + τ) j = total r' (0 + τ) j + j * ρ := by
    simp only [total]; rw [sum_congr rfl fun i _ => more (0 + τ + i) (by omega), sum_add_distrib, sum_const, card_range, nsmul_eq_mul]
  rw [total_add, total_add, this]; ring

/-! ### A state that writes along its doubt -/

section State
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {w0 : k → ℝ} {d : ℕ → k → ℝ} {r : ℕ → ℝ}

/-- **Keys that know that lengths add up learn nothing from the cut.** `x`, `x1`, `x2` are the keys of a total, of its first part and of the rest. -/
theorem same_key {x x1 x2 : k → ℝ} (h : x = x1 + x2) (w : k → ℝ) (P : Matrix k k ℝ) : w + (0 - (x - x1 - x2) ⬝ᵥ w) • Belief.gain v P (x - x1 - x2) = w ∧ Belief.stepP v (x - x1 - x2) P = P := by
  have e : x - x1 - x2 = 0 := by rw [h]; abel
  have g : Belief.gain v P (0 : k → ℝ) = 0 := by rw [Belief.gain, mulVec_zero, smul_zero]
  rw [e, g, smul_zero, add_zero, Belief.stepP, Belief.kda, g]; simp

/-- **A row made of rows already written is known up to their noise**: its doubt and the error that will be met there, if some weights `θ` fit the rows. For the halving to length `2 m` in totals, made of single steps from `t`, `Σ a²` is `2 m`: the first `m` steps from length `2 m`, less the `m` steps from length `m`. -/
theorem known_row (hv : 0 < v) (hP : P0.PosDef) {n : ℕ} (a : ℕ → ℝ) {c : k → ℝ} (made : c = ∑ t ∈ range n, a t • d t) {θ : k → ℝ} (fits : ∀ t < n, r t = d t ⬝ᵥ θ) :
    c ⬝ᵥ cov v P0 d n *ᵥ c ≤ v * ∑ t ∈ range n, a t ^ 2 ∧ (∑ t ∈ range n, a t * r t - c ⬝ᵥ told v P0 w0 d r n) ^ 2 ≤ v * (∑ t ∈ range n, a t ^ 2) * Belief.energy P0 w0 θ := by
  have h1 : c ⬝ᵥ cov v P0 d n *ᵥ c ≤ v * ∑ t ∈ range n, a t ^ 2 := by simpa [← made] using put_together (d := d) hv hP c a n
  refine ⟨h1, ?_⟩
  have h2 := far_error (w0 := w0) (d := d) (r := r) hv hP θ c n
  rw [sum_eq_zero (fun t ht => by rw [fits t (mem_range.1 ht), sub_self]; norm_num), mul_zero, add_zero] at h2
  have e : ∑ t ∈ range n, a t * r t = c ⬝ᵥ θ := by rw [made, sum_dotProduct]; exact sum_congr rfl fun t ht => by rw [fits t (mem_range.1 ht), smul_dotProduct, smul_eq_mul]
  rw [e, ← dotProduct_sub, show θ - told v P0 w0 d r n = -(told v P0 w0 d r n - θ) by abel, dotProduct_neg, neg_sq]
  have h3 : 0 ≤ Belief.energy P0 w0 θ := by rw [Belief.energy]; exact form_nonneg hP.inv _
  exact h2.trans (mul_le_mul_of_nonneg_right h1 h3)
end State

/-! ### Histories, chance, and a learner that learns -/

section Tree
variable {A O : Type*} [Fintype O] (q r : List (A × O) → A → O → ℝ) (g : List (A × O) → A)

/-- `q` the chance of what comes, `r` the pay with it, `g` the learner's own act at each history, as learnt by then. All pay in the mean over `n` acts, `a` first. -/
def pays : ℕ → List (A × O) → A → ℝ
  | 0, _, _ => 0
  | n + 1, h, a => ∑ o, q h a o * (r h a o + pays n ((a, o) :: h) (g ((a, o) :: h)))

/-- The mean of `F` at the history `n + 1` acts later. -/
def after : ℕ → List (A × O) → A → (List (A × O) → ℝ) → ℝ
  | 0, h, a, F => ∑ o, q h a o * F ((a, o) :: h)
  | n + 1, h, a, F => ∑ o, q h a o * after n ((a, o) :: h) (g ((a, o) :: h)) F

variable {q r g}

/-- **Any cut is right for the learner's own acts**, if the rest is read at the history as it is by then: all learnt in between is in it. -/
theorem split (i j : ℕ) (h : List (A × O)) (a : A) : pays q r g (i + 1 + j) h a = pays q r g (i + 1) h a + after q g i h a (fun h' => pays q r g j h' (g h')) := by
  induction i generalizing h a with
  | zero => rw [zero_add, add_comm 1 j]; simp only [pays, after, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
  | succ i ih =>
    rw [show i + 1 + 1 + j = i + 1 + j + 1 by ring, pays, pays, after, ← sum_add_distrib]
    exact sum_congr rfl fun o _ => by rw [ih]; ring

/-- **What an act teaches reaches its claim in one equation.** Two acts at one history part by what they pay over the first part, and by what the learner makes later of what each has shown. -/
theorem lesson (i j : ℕ) (h : List (A × O)) (a b : A) : pays q r g (i + 1 + j) h a - pays q r g (i + 1 + j) h b = (pays q r g (i + 1) h a - pays q r g (i + 1) h b) + (after q g i h a (fun h' => pays q r g j h' (g h')) - after q g i h b (fun h' => pays q r g j h' (g h'))) := by
  rw [split, split]; ring

lemma after_smul (c : ℝ) (F : List (A × O) → ℝ) : ∀ (n : ℕ) (h : List (A × O)) (a : A), after q g n h a (fun h' => c * F h') = c * after q g n h a F
  | 0, h, a => by simp only [after, mul_sum]; exact sum_congr rfl fun o _ => by ring
  | n + 1, h, a => by simp only [after, mul_sum]; exact sum_congr rfl fun o _ => by rw [after_smul c F n]; ring

/-- **Pinned over all histories**, by the length 1. -/
theorem tree_pins {S : ℕ → List (A × O) → A → ℝ} (one : ∀ h a, S 1 h a = ∑ o, q h a o * r h a o)
    (half : ∀ k h a, S (2 ^ (k + 1)) h a = (S (2 ^ k) h a + after q g (2 ^ k - 1) h a (fun h' => S (2 ^ k) h' (g h'))) / 2) : ∀ k h a, 2 ^ k * S (2 ^ k) h a = pays q r g (2 ^ k) h a
  | 0, h, a => by simp [one, pays]
  | k + 1, h, a => by
    have ih := tree_pins one half k
    have hp : 2 ^ k - 1 + 1 = 2 ^ k := Nat.sub_add_cancel Nat.one_le_two_pow
    have e := split (q := q) (r := r) (g := g) (2 ^ k - 1) (2 ^ k) h a
    rw [hp, ← funext fun h' => ih h' (g h'), after_smul, ← ih, show 2 ^ k + 2 ^ k = 2 ^ (k + 1) by ring] at e
    rw [half, e]; ring
end Tree

/-- **A rest read later is the more left to luck.** `o` is what the first act shows, `u` what comes until the rest is read, `X` the worth of the rest there. Its square about the mean is that of what could be told from it already after the first act, and all the luck in between. -/
theorem later_cut {O U : Type*} [Fintype O] [Fintype U] {q : O → ℝ} {p : O → U → ℝ} (hp : ∀ o, ∑ u, p o u = 1) (X : O → U → ℝ) (μ : ℝ) :
    ∑ o, q o * ∑ u, p o u * (X o u - μ) ^ 2 = ∑ o, q o * (∑ u, p o u * X o u - μ) ^ 2 + ∑ o, q o * ∑ u, p o u * (X o u - ∑ u, p o u * X o u) ^ 2 := by
  rw [← sum_add_distrib]
  refine sum_congr rfl fun o _ => ?_
  rw [← mul_add]; congr 1
  set y := ∑ u, p o u * X o u with hy
  have e : ∀ u, p o u * (X o u - μ) ^ 2 = p o u * (X o u - y) ^ 2 + (2 * (y - μ) * (p o u * X o u) + p o u * (μ ^ 2 - y ^ 2)) := fun u => by ring
  rw [sum_congr rfl fun u _ => e u, sum_add_distrib, sum_add_distrib, ← mul_sum, ← sum_mul, hp, ← hy]; ring

/-! ### Not for best acts -/

/-- Places 0, 1, then a dud 2 and a rich place 3. At 1 one act takes a pay of 1 and leads to the dud, the other pays nothing and leads to the rich place, which pays 1 an act. -/
def fork (x : Fin 4) (a : Bool) : Fin 4 := if x = 0 then 1 else if x = 1 then (if a then 2 else 3) else x
def forkPay (x : Fin 4) (a : Bool) : ℝ := if x = 3 ∨ x = 1 ∧ a = true then 1 else 0

/-- **Two best halves aren't a best whole.** Along the lived way 0, 1, 3 the first half is claimed at 1, by the pay at hand; the second, from the rich place, at 2. Together 3, and no four acts earn more than 2. -/
theorem not_best : Loops.best fork forkPay 2 0 + Loops.best fork forkPay 2 (fork (fork 0 false) false) = 3 ∧ Loops.best fork forkPay 4 0 = 2 := by
  have sup : ∀ F : Bool → ℝ, univ.sup' univ_nonempty F = max (F true) (F false) := fun F => by
    refine le_antisymm (sup'_le _ _ fun a _ => ?_) (max_le (le_sup' F (mem_univ _)) (le_sup' F (mem_univ _)))
    cases a; exacts [le_max_right _ _, le_max_left _ _]
  simp only [Loops.best, sup, fork, forkPay]
  constructor <;> norm_num

end FarHalves
end Bamdp

#print axioms Bamdp.FarHalves.halves_error
#print axioms Bamdp.FarHalves.lived_pins
#print axioms Bamdp.FarHalves.one_by_one
#print axioms Bamdp.FarHalves.halves_tight
#print axioms Bamdp.FarHalves.links_error
#print axioms Bamdp.FarHalves.single_error
#print axioms Bamdp.FarHalves.luck
#print axioms Bamdp.FarHalves.open_end
#print axioms Bamdp.FarHalves.no_stretch
#print axioms Bamdp.FarHalves.halves_rank
#print axioms Bamdp.FarHalves.halves_wrong
#print axioms Bamdp.FarHalves.links_rank
#print axioms Bamdp.FarHalves.links_wrong
#print axioms Bamdp.FarHalves.short_enough
#print axioms Bamdp.FarHalves.lasting
#print axioms Bamdp.FarHalves.same_key
#print axioms Bamdp.FarHalves.known_row
#print axioms Bamdp.FarHalves.split
#print axioms Bamdp.FarHalves.lesson
#print axioms Bamdp.FarHalves.tree_pins
#print axioms Bamdp.FarHalves.later_cut
#print axioms Bamdp.FarHalves.not_best
