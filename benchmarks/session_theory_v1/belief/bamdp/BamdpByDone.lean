import BamdpLeastPlan

/-!
# Price what a way tells by the episodes DONE

The body in episodes and the exact normal belief of `PricedEpisodes`: moves known and sure, pay `φ · v` and normal chance, a way held through an episode. No draws, no imagined worlds. All losses are in the mean over the belief at the start, `V` for the agent here, `V'` for any other that acts on its record.

**In short.** After `m` episodes live the way that has the least of: what it gives away by the mean, and `m + 1` times what isn't known after it (`count_done`; `s(P) = ½ tr D P⁻¹`). The agent isn't told how long it lives. In every body where more can always be asked on top of any way (`Asks`) it is within `5 (κ + 2) (1 + 4 c (1 + log N) (κ + 2))` of any agent, from any belief and mean, for every `N`, with nothing beside (`by_done`). There is such an agent, found nearly and measurable (`there_is`). Where the least loss grows by a factor with each doubling of the life, the log goes (`no_log`). A chain of more places than directions is such a body (`chain_asks`, `chain_done`, `chain_rate`).

**1. The class** (`Asks`).
* Moves are sure, and at each mean there is a best way. What a way `u` tells beside the best place for `w` has parts `Z i` at the costs `e i`; all of them together cost no more than `c` times what `u` loses in the world `w`. On top of ANY way, at any mean, `t Z i` can be told for `t · e i`, for every `t > 0`. No part tells more than `β` for its cost; `β` is only in how nearly the best must be found, and not in the bound.
* A stray to both sides isn't enough. `u ± θ e` tell `told u ± θ X + θ² Δ`, and the doubt is convex, so the mean of the two doubts is above the doubt at the mean telling, by as much as is to be won. `X` has to go within the episode. In a chain a pattern over the acts does it that the places lived don't see (`unseen`); one sign is then taken for the cost's sake.
* It breaks where an episode has few acts. By hand: one act, `P = p · 1`, telling `a aᵀ / Y²`. The doubt after it hangs on `|a|` alone, so the best way by the price lies along the mean, however dear the other directions are (`lone_way` in `BamdpLinearEpisodes`; at that even belief, not for a whole life). Such a body is in the class if `j` episodes are held as one, when `j` times the acts are more than the directions; then the rivals hold them too here; for rivals that choose each episode see `free_rivals` in `BamdpLinearEpisodes`.

**2. Why it holds.**
* `price_held`: no telling is worth more than `4 c` times its cost by the fall after the way lived. `4` and not `1` since the best is only nearly found.
* `done_paid`: so the falls met later in the same life are `1 / m` of what they would have cost, and `Paid` holds with `λ = 4 c (1 + log N)`. The first episode's own doubt needs no price: any agent pays it.
* `done_gives`: what it gives away is no more than twice what it doesn't know, summed over the life by parts. That needs `m + 1`, the episode at hand counted. Twice, for the `η` of the search (`Close`: `η` no more than the doubt, and no more than what is known over `β`).

**3. The log.**
* `double`: from `K` episodes to `2 K` the root of what isn't known grows by no more than a constant times the root of what some agent loses in `2 K`. In the later half the weights `1 / m` sum to one, and the first half's own cost comes in under a root.
* `no_log`: if some agent, its own for each length, loses `D₀ + E i` at `2 ^ i`, and `E` grows by a factor each time, then the one agent loses a constant times `E I`, and `(I + 1)²` times `D₀`.
* So the log stands only at what doesn't grow. Where the least loss is itself a log, `by_done` is the better of the two, and it isn't known whether its log is needed: no body is shown where it is. In a chain it isn't, nor the `log²` below: within `9 + 3456 d² / |J|` for every `N` (`chain_free` in `review/untilwrong/UntilWrongByDone.lean`), since some way always costs and leaves no more than `a √m` (`direct`, any body).
* `chain_rate`: in a chain, at `N = 2 ^ I`: `(I + 1)²` times the first doubt, and `√N` as any agent must (`chain_floor`), up to a number that hangs on `S` alone. By hand: so within a constant of any agent once `√N` is above the first doubt times `log² N`, where two axes are wide.

**The first episodes** cost nothing that isn't in the bound. What isn't known at the start is lost once by any agent. But `D₀` has the `log²` on it, and whether it must isn't known.

What it does not say.
* Not how the best by that price is computed. `there_is` goes through a list of all ways.
* Moves by chance are out: the price then holds in the mean over the courses of an episode, and `Paid` asks it of each. By hand that could be mended by taking the mean over lives before the test; not done.
* `κ` stays, and with it keys without bound: bounded acts, finitely many ways and corners are out (`bounded_flat` in `review/untilwrong/UntilWrongLeastPlan.lean`).
* The numbers are large: `c = 4 S²` for a chain, from rough counting. `no_log` has `c²` in it and `by_done` has `c`.
* `no_log` is for `N` a power of two. For others, live on to the next one: it loses no less.
* Rivals hold their way through an episode as the agent does. Pay is linear in the keys, the chance normal and of known size.
* That the price for one long life is by what is done, and not by what is left, is in `BamdpFullBeliefAny`. No claim that any step is new.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal
namespace Bamdp
namespace ByDone
open Gaussian PricedEpisodes KeepLiving LeastPlan
local notation "sure" => PricedEpisodes.doubt

/-! ### The bodies, and the agent -/

section General
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N : ℕ} {Y κ c β : ℝ}

/-- **Bodies in which more can always be asked, on top of any way.** Moves are sure (`o₀`), and at each mean there is a best way. `Δ w u`: what `u` tells beside the best place for `w`. It has parts `Z i`, the part `i` for `e i`, all together for no more than `c` times what `u` loses in the world `w`. On top of ANY way `u₀`, at any mean, `t` times such a part can be told for `t` times as much, for every `t > 0`. No part tells more than `β` for its cost. -/
structure Asks (B : Body k U O L) (Y : ℝ) (top : (k → ℝ) → ℝ) (Δ : (k → ℝ) → U → O → Matrix k k ℝ) (o₀ : O) (c β : ℝ) : Prop where
  hc : 0 ≤ c
  hβ : 0 ≤ β
  one : ∀ o, o = o₀
  best : ∀ m, ∃ u, B.pay m u = top m
  parts : ∀ w u, ∃ (n : ℕ) (e : ℕ → ℝ) (Z : ℕ → Matrix k k ℝ), (∀ i < n, 0 ≤ e i ∧ (Z i).PosSemidef ∧ Under (Z i) ((β * e i) • (1 : Matrix k k ℝ)) ∧
      ∀ m u₀, ∀ t > 0, ∃ v, top m - B.pay m v ≤ top m - B.pay m u₀ + t * e i ∧ Under (B.told Y L u₀ o₀ + t • Z i) (B.told Y L v o₀)) ∧
    ∑ i ∈ range n, e i ≤ c * (top w - B.pay w u) ∧ Under (Δ w u o₀) (∑ i ∈ range n, Z i)

/-- What is known after the way `u`. -/
noncomputable def then_known (B : Body k U O L) (M : Mind k H Y) (o₀ : O) (h : H) (u : U) : Matrix k k ℝ := (M.C h)⁻¹ + B.told Y L u o₀

/-- What a way gives away by the mean, and `m + 1` times what isn't known after it: `m` the episodes DONE. -/
noncomputable def count_done (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (o₀ : O) (m : ℕ) (h : H) (u : U) : ℝ :=
  top (M.mean h) - B.pay (M.mean h) u + (m + 1) * sure g (then_known B M o₀ h u)

/-- **The agent**: `act m h`, the way at the record `h` after `m` episodes, is the best by `count_done` or within `η h` of it. It isn't told how long it will live. -/
def Nearly (B : Body k U O L) (M : Mind k H Y) (top : (k → ℝ) → ℝ) (g : ι → k → ℝ) (o₀ : O) (η : H → ℝ) (act : ℕ → H → U) : Prop :=
  ∀ m h u, count_done B M top g o₀ m h (act m h) ≤ count_done B M top g o₀ m h u + η h

/-- To live `N` episodes by `act`. (`Body.lose` counts those left.) -/
def run (act : ℕ → H → U) (N n : ℕ) : H → U := act (N - 1 - n)

/-- How nearly the best has to be found: beside what isn't known, and beside what is. -/
structure Close (M : Mind k H Y) (g : ι → k → ℝ) (β : ℝ) (η : H → ℝ) : Prop where
  pos : ∀ h, 0 < η h
  doubt : ∀ h, η h ≤ sure g (M.C h)⁻¹
  known : ∀ h, Under ((η h * β) • (1 : Matrix k k ℝ)) (M.C h)⁻¹

variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F : (k → ℝ) → Matrix k k ℝ} {Δ : (k → ℝ) → U → O → Matrix k k ℝ} {o₀ : O} {η : H → ℝ} {act : ℕ → H → U}

lemma one_form (a : ℝ) (y : k → ℝ) : y ⬝ᵥ (a • (1 : Matrix k k ℝ)) *ᵥ y = a * (y ⬝ᵥ y) := by rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]

lemma psd_form {Z : Matrix k k ℝ} (hZ : Z.PosSemidef) (y : k → ℝ) : 0 ≤ y ⬝ᵥ Z *ᵥ y := by
  have := hZ.dotProduct_mulVec_nonneg y; rwa [star_trivial] at this

lemma known_pos (h u) : (then_known B M o₀ h u).PosDef := (M.pos h).inv.add_posSemidef (told_psd B L u o₀)

lemma known_more (h u) : Under (M.C h)⁻¹ (then_known B M o₀ h u) := fun y => by
  rw [then_known, add_mulVec, dotProduct_add]; linarith [psd_form (told_psd (Y := Y) B L u o₀) y]

/-- What a telling `t Z` takes off the doubt, where `Z` is within `b` times what is known. -/
lemma drop {K Z : Matrix k k ℝ} (hK : K.PosDef) (hZ : Z.PosSemidef) {b t : ℝ} (hb : 0 < b) (ht : 0 < t) (h : Under Z (b • K)) :
    t * (fall g K * Z).trace ≤ (1 + t * b) * (sure g K - sure g (K + t • Z)) := by
  have hA : (K + t • Z).PosDef := hK.add_posSemidef (hZ.smul ht.le)
  have h1 : ∀ l, t * ((K⁻¹ *ᵥ g l) ⬝ᵥ Z *ᵥ (K⁻¹ *ᵥ g l)) ≤ (1 + t * b) * (g l ⬝ᵥ K⁻¹ *ᵥ g l - g l ⬝ᵥ (K + t • Z)⁻¹ *ᵥ g l) := fun l => by
    have e := inv_form_eq hA (g l)
    set x := K⁻¹ *ᵥ g l with hx
    set y := (K + t • Z)⁻¹ *ᵥ g l
    have e1 : K *ᵥ x = g l := (undo hK _).1
    have e2 : g l ⬝ᵥ y = y ⬝ᵥ K *ᵥ x := by rw [e1, dotProduct_comm]
    have e3 : g l ⬝ᵥ x = x ⬝ᵥ K *ᵥ x := by rw [e1, dotProduct_comm]
    have k1 := form_swap hK.1 x y
    have z1 := form_swap hZ.1 x y
    have p1 := h (x - y)
    have p2 := psd_form hZ (x - y - (t * b) • y)
    simp only [smul_mulVec, add_mulVec, mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, dotProduct_add, dotProduct_smul, smul_dotProduct, smul_eq_mul] at e p1 p2
    rw [e, e2, e3]
    set a := x ⬝ᵥ Z *ᵥ x
    set a' := y ⬝ᵥ Z *ᵥ y
    set q := y ⬝ᵥ Z *ᵥ x
    set r := x ⬝ᵥ K *ᵥ x
    set r' := y ⬝ᵥ K *ᵥ y
    set v := y ⬝ᵥ K *ᵥ x
    rw [z1] at p1 p2; rw [k1] at p1
    -- `b (x - y) K (x - y) ≥ (x - y) Z (x - y)`, and a square
    have q1 : a - 2 * q + a' ≤ b * (r - 2 * v + r') := by linarith
    have q2 : 0 ≤ (a - 2 * q + a') - 2 * (t * b) * (q - a') + (t * b) ^ 2 * a' := by linarith
    have q3 : 0 ≤ b * (r - 2 * v + r') - 2 * (t * b) * (q - a') + (t * b) ^ 2 * a' := by linarith
    have q4 : 0 ≤ (r - 2 * v + r') - 2 * t * (q - a') + t ^ 2 * b * a' := by
      have : b * ((r - 2 * v + r') - 2 * t * (q - a') + t ^ 2 * b * a') = b * (r - 2 * v + r') - 2 * (t * b) * (q - a') + (t * b) ^ 2 * a' := by ring
      exact nonneg_of_mul_nonneg_right (this ▸ q3) hb
    have q5 := mul_le_mul_of_nonneg_left q1 ht.le
    have q6 : (1 + t * b) * (r - (2 * v - (r' + t * a'))) = (r - 2 * v + r') + t * (b * (r - 2 * v + r')) + t * a' + t ^ 2 * b * a' := by ring
    refine le_trans ?_ (le_of_eq (q6.symm.trans (by ring)))
    linarith
  have h2 := sum_le_sum fun l (_ : l ∈ univ) => h1 l
  rw [← mul_sum, ← mul_sum, sum_sub_distrib] at h2
  rw [fall_asks, PricedEpisodes.doubt, PricedEpisodes.doubt]; linarith

/-- **No telling is worth more than its cost, by the fall after the way lived.** -/
lemma price_held (A : Asks B Y top Δ o₀ c β) (hη : Close M g β η) (hn : Nearly B M top g o₀ η act) (m h w u) :
    (m + 1) * (fall g (then_known B M o₀ h (act m h)) * Δ w u o₀).trace ≤ 4 * c * (top w - B.pay w u) := by
  obtain ⟨n, e, Z, hi, he, hZ⟩ := A.parts w u
  set K := then_known B M o₀ h (act m h) with hK
  have K0 : K.PosDef := known_pos h _
  have m0 : (0 : ℝ) < m + 1 := by positivity
  have h1 : ∀ i ∈ range n, (m + 1) * (fall g K * Z i).trace ≤ 4 * e i := fun i hin => by
    obtain ⟨e0, z0, zb, hv⟩ := hi i (mem_range.1 hin)
    have E := hη.pos h
    rcases e0.eq_or_lt with e0 | e0
    · have := asks_under (fall_shape (g := g) K) zb
      rw [← e0, mul_zero, zero_smul, mul_zero, trace_zero] at this
      rw [← e0, mul_zero]; exact mul_nonpos_of_nonneg_of_nonpos m0.le this
    obtain ⟨v, v1, v2⟩ := hv (M.mean h) (act m h) (η h / e i) (by positivity)
    have h2 := drop (g := g) K0 z0 (b := e i / η h) (t := η h / e i) (by positivity) (by positivity) fun y => by
      refine (zb y).trans ?_
      have a1 := hη.known h y
      have a2 := known_more (B := B) (M := M) (o₀ := o₀) h (act m h) y
      rw [one_form] at a1
      rw [one_form, smul_mulVec, dotProduct_smul, smul_eq_mul]
      have a3 := mul_le_mul_of_nonneg_left (a1.trans a2) (by positivity : 0 ≤ e i / η h)
      refine le_trans (le_of_eq ?_) a3
      field_simp
    rw [show η h / e i * (e i / η h) = 1 by field_simp] at h2
    have h3 : sure g (then_known B M o₀ h v) ≤ sure g (K + (η h / e i) • Z i) := doubt_mono (K0.add_posSemidef (z0.smul (by positivity))) (known_pos h v) fun y => by
      have := v2 y
      rw [hK, then_known, then_known]
      simp only [add_mulVec, dotProduct_add] at this ⊢; linarith
    have h4 := hn m h v
    rw [count_done, count_done, ← hK] at h4
    have h5 := mul_le_mul_of_nonneg_left h3 m0.le
    have h6 := mul_le_mul_of_nonneg_left h2 m0.le
    rw [div_mul_cancel₀ _ e0.ne'] at v1
    have h7 : η h / e i * ((m + 1) * (fall g K * Z i).trace) ≤ 4 * η h := by linarith
    rw [div_mul_eq_mul_div, div_le_iff₀ e0] at h7
    have : η h * ((m + 1) * (fall g K * Z i).trace) ≤ η h * (4 * e i) := by linarith
    exact le_of_mul_le_mul_left this E
  have h2 := asks_under (fall_shape (g := g) K) hZ
  rw [Finset.mul_sum, trace_sum] at h2
  have h3 := sum_le_sum h1
  rw [← mul_sum, ← mul_sum] at h3
  have h4 := mul_le_mul_of_nonneg_left h2 m0.le
  linarith

/-- What is known an episode later. -/
lemma life_next (hY : 0 < Y) (ho : ∀ o, o = o₀) {σ : ℕ → H → U} (n) : ∀ (h : H) (r : ℕ → H), Life B M σ n h r → ∀ m, m + 1 < n → (M.C (r m))⁻¹ = then_known B M o₀ (r (m + 1)) (σ (m + 1) (r (m + 1))) := by
  induction n with
  | zero => intro h r _ m hm; omega
  | succ n ih =>
    rintro h r ⟨rfl, o, h', _, hg, hl⟩ m hm
    rcases (Nat.lt_succ_iff.1 hm).eq_or_lt with rfl | hm
    · obtain ⟨e, _⟩ := hl
      rw [e, goes_told B M hY _ o L _ h' hg, ho o, then_known]
    · exact ih h' r hl m hm

lemma ones (N n : ℕ) (hn : n < N) : ∑ m ∈ range n, ((N - 1 - m : ℕ) : ℝ)⁻¹ ≤ 1 + Real.log N := by
  have h1 : ∑ m ∈ range n, ((N - 1 - m : ℕ) : ℝ)⁻¹ = ∑ j ∈ (range n).image fun m => N - 1 - m - 1, ((j : ℝ) + 1)⁻¹ := by
    rw [sum_image fun a ha b hb h => by simp only [coe_range, Set.mem_Iio] at ha hb h; omega]
    refine Finset.sum_congr rfl fun m hm => ?_
    have := mem_range.1 hm
    rw [show ((N - 1 - m : ℕ) : ℝ) = ((N - 1 - m - 1 : ℕ) : ℝ) + 1 by exact_mod_cast (by omega : N - 1 - m = N - 1 - m - 1 + 1)]
  rw [h1]
  refine (sum_le_sum_of_subset_of_nonneg (fun j hj => ?_) fun _ _ _ => by positivity).trans (inv_sum_le (by omega : 0 < N))
  obtain ⟨m, hm, rfl⟩ := mem_image.1 hj
  have := mem_range.1 hm; exact mem_range.2 (by omega)

/-- **Its price is paid**, with `λ = 4 c (1 + log N)`: the falls it met are `1 / m` of what the asking for them would have cost. -/
theorem done_paid (R : Bends B top g κ) (A : Asks B Y top Δ o₀ c β) (hY : 0 < Y) (hη : Close M g β η) (hn : Nearly B M top g o₀ η act) (N : ℕ) (h : H) :
    Paid B M top g Δ (4 * c * (1 + Real.log N)) (run act N) N h := fun r hr n hnN w u o => by
  rw [A.one o]
  have l0 : 0 ≤ top w - B.pay w u := sub_nonneg.2 (R.up w u)
  have c0 := A.hc
  have h1 : ∀ m ∈ range n, (fall g (M.C (r m))⁻¹ * Δ w u o₀).trace ≤ 4 * c * (top w - B.pay w u) * ((N - 1 - m : ℕ) : ℝ)⁻¹ := fun m hm => by
    have hm := mem_range.1 hm
    have h2 := price_held A hη hn (N - 1 - (m + 1)) (r (m + 1)) w u
    rw [life_next hY A.one N h r hr m (by omega)]
    have e : ((N - 1 - (m + 1) : ℕ) : ℝ) + 1 = (N - 1 - m : ℕ) := by exact_mod_cast (by omega : N - 1 - (m + 1) + 1 = N - 1 - m)
    have p : (0 : ℝ) < (N - 1 - m : ℕ) := by exact_mod_cast (by omega : 0 < N - 1 - m)
    rw [e] at h2
    rw [← div_eq_mul_inv, le_div_iff₀ p, mul_comm]; exact h2
  refine (sum_le_sum h1).trans ?_
  rw [← mul_sum]
  exact (mul_le_mul_of_nonneg_left (ones N n hnN) (by positivity : 0 ≤ 4 * c * (top w - B.pay w u))).trans (le_of_eq (by ring))

/-- Summed by parts. -/
lemma parts_sum {s q : ℕ → ℝ} (N : ℕ) (hq : ∀ j, 0 ≤ q j) (h : ∀ j, j + 1 < N → q (j + 1) = s j) : ∀ n ≤ N, ∑ j ∈ range n, ((N - j : ℕ) : ℝ) * (s j - q j) ≤ ∑ j ∈ range n, s j + ((N - n : ℕ) : ℝ) * (if n = 0 then 0 else s (n - 1)) := fun n => by
  induction n with
  | zero => intro _; simp
  | succ n ih =>
    intro hn
    have h1 := ih (by omega)
    rw [sum_range_succ, sum_range_succ, ite_eq_right (Nat.succ_ne_zero n), Nat.add_sub_cancel]
    have e : ((N - n : ℕ) : ℝ) = (N - (n + 1) : ℕ) + 1 := by exact_mod_cast (by omega : N - n = N - (n + 1) + 1)
    have h2 : ((N - n : ℕ) : ℝ) * (if n = 0 then 0 else s (n - 1)) ≤ ((N - n : ℕ) : ℝ) * q n := by
      refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
      rcases n with _ | n
      · simpa using hq 0
      · rw [ite_eq_right (Nat.succ_ne_zero n), Nat.add_sub_cancel, h n (by omega)]
    have h3 : ((N - n : ℕ) : ℝ) * (s n - q n) = ((N - (n + 1) : ℕ) : ℝ) * s n + s n - ((N - n : ℕ) : ℝ) * q n := by rw [mul_sub, e]; ring
    linarith

/-- **And its asking pays**: what it gives away by its mean is no more than twice what it doesn't know, summed over each life. -/
theorem done_gives (R : Bends B top g κ) (A : Asks B Y top Δ o₀ c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g o₀ η act) (N : ℕ) (h : H) :
    given B M top (run act N) N h ≤ ENNReal.ofReal 2 * unknown B M g (run act N) N h := by
  have hσ : ∀ n, Measurable (run act N n) := fun n => ha _
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have mc : ∀ _ : ℕ, Measurable fun p : (k → ℝ) × H => ENNReal.ofReal (sure g (M.C p.2)⁻¹) := fun _ => (doubt_meas.comp measurable_snd).ennreal_ofReal
  have m1 : Measurable fun w => M.bel h w * count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act N) N w h := (M.bel_meas h).mul ((count_meas B M mc hσ N).comp mh)
  rw [given, unknown, ← lintegral_const_mul _ m1]
  refine lintegral_mono fun w => ?_
  rw [mul_left_comm]
  refine mul_le_mul_right ?_ _
  have h1 := count_lives B M (σ := run act N) (f := fun m _ h => ENNReal.ofReal (top (M.mean h) - B.pay (M.mean h) (run act N m h))) (g := fun _ _ h => ENNReal.ofReal 2 * ENNReal.ofReal (sure g (M.C h)⁻¹)) hY w 0 N 0 0 h fun r hr => by
    rw [zero_add, zero_add, zero_add, ← mul_sum, ← ENNReal.ofReal_sum_of_nonneg fun m _ => sure_nn (r m), ← ENNReal.ofReal_sum_of_nonneg fun m _ => sub_nonneg.2 (R.up _ _), ← ENNReal.ofReal_mul (by norm_num)]
    refine ENNReal.ofReal_le_ofReal ?_
    set q : ℕ → ℝ := fun j => sure g (then_known B M o₀ (r j) (run act N j (r j))) with hq
    have h2 : ∀ j ∈ range N, top (M.mean (r j)) - B.pay (M.mean (r j)) (run act N j (r j)) ≤ ((N - j : ℕ) : ℝ) * (sure g (M.C (r j))⁻¹ - q j) + sure g (M.C (r j))⁻¹ := fun j hj => by
      have hj := mem_range.1 hj
      obtain ⟨u, hu⟩ := A.best (M.mean (r j))
      have h3 := hn (N - 1 - j) (r j) u
      have h4 : sure g (then_known B M o₀ (r j) u) ≤ sure g (M.C (r j))⁻¹ := doubt_mono (M.pos _).inv (known_pos _ u) (known_more _ u)
      have e : ((N - 1 - j : ℕ) : ℝ) + 1 = (N - j : ℕ) := by exact_mod_cast (by omega : N - 1 - j + 1 = N - j)
      rw [count_done, count_done, hu, sub_self, zero_add, e] at h3
      have h5 := mul_le_mul_of_nonneg_left h4 (Nat.cast_nonneg (α := ℝ) (N - j))
      have h6 := hη.doubt (r j)
      simp only [hq, run]; linarith
    have h3 := parts_sum (s := fun j => sure g (M.C (r j))⁻¹) (q := q) N (fun j => PricedEpisodes.doubt_nonneg (known_pos _ _)) (fun j hj => by simp only [hq]; rw [life_next hY A.one N h r hr j hj]) N le_rfl
    rw [Nat.sub_self, Nat.cast_zero, zero_mul, add_zero] at h3
    have h4 := sum_le_sum h2
    rw [sum_add_distrib] at h4
    linarith
  rw [zero_add, zero_add, zero_add, count_mul B M mc hσ] at h1
  exact h1

/-- **The agent by the episodes done is near any agent**, in every body of the class: any belief, any mean, any number of episodes, nothing beside, and the agent isn't told the number. -/
theorem by_done (R : Bends B top g κ) (D : Beside B Y F Δ) (A : Asks B Y top Δ o₀ c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g o₀ η act)
    {N : ℕ} (hN : 0 < N) {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal (5 * (κ + 2) * (1 + 4 * c * (1 + Real.log N) * (κ + 2))) * ∫⁻ w, M.bel h w * B.lose M top σ' N w h := by
  have l0 := Real.log_nonneg (show (1 : ℝ) ≤ N by exact_mod_cast hN)
  have c0 := A.hc
  exact near_bayes_paying R D hY (by positivity) (by norm_num) (fun n => ha _) hσ' (done_paid R A hY hη hn N h) (done_gives R A hY hη ha hn N h)

/-! ### There is such an agent -/

open scoped MatrixOrder Matrix.Norms.Operator in
lemma form_le_trace {C : Matrix k k ℝ} (hC : C.PosDef) (y : k → ℝ) : y ⬝ᵥ C *ᵥ y ≤ C.trace * (y ⬝ᵥ y) := by
  obtain ⟨S, hS⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.1 hC.posSemidef.nonneg
  have h1 : y ⬝ᵥ C *ᵥ y = ∑ i, (∑ j, S i j * y j) ^ 2 := by
    rw [hS, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, transpose_transpose]
    simp only [dotProduct, mulVec, sq]
  have h2 : C.trace = ∑ i, ∑ j, S i j ^ 2 := by
    rw [hS, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial, trace, sum_comm]
    simp only [diag_apply, Matrix.mul_apply, Matrix.transpose_apply, sq]
  rw [h1, h2, sum_mul]
  refine sum_le_sum fun i _ => (sum_mul_sq_le_sq_mul_sq univ _ _).trans (le_of_eq ?_)
  simp only [dotProduct, sq]

lemma least_known {C : Matrix k k ℝ} (hC : C.PosDef) (ht : 0 < C.trace) (y : k → ℝ) : 1 / C.trace * (y ⬝ᵥ y) ≤ y ⬝ᵥ C⁻¹ *ᵥ y := by
  have h1 := inv_form_ge hC y ((1 / C.trace) • y)
  have h2 := mul_le_mul_of_nonneg_left (form_le_trace hC y) (by positivity : 0 ≤ (1 / C.trace) ^ 2)
  simp only [mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul] at h1
  have e : (1 / C.trace) ^ 2 * (C.trace * (y ⬝ᵥ y)) = 1 / C.trace * (y ⬝ᵥ y) := by field_simp
  rw [e] at h2; nlinarith

/-- **There is such an agent**, a function of its record that can be measured, wherever a list of ways comes as near as one likes to any. -/
theorem there_is (M : Mind k H Y) (R : Bends B top g κ) (hβ : 0 ≤ β) {l : ι} (hg : g l ≠ 0) (a : ℕ → U) (dense : ∀ m h u, ∀ ε > 0, ∃ i, count_done B M top g o₀ m h (a i) ≤ count_done B M top g o₀ m h u + ε) :
    ∃ η act, Close M g β η ∧ (∀ m, Measurable (act m)) ∧ Nearly B M top g o₀ η act := by
  have : Nonempty k := by
    by_contra hk; exact hg (funext fun i => (hk ⟨i⟩).elim)
  have t0 : ∀ h, 0 < (M.C h).trace := fun h => (M.pos h).trace_pos
  have s0 : ∀ h, 0 < sure g (M.C h)⁻¹ := fun h => by
    refine mul_pos (by norm_num) (sum_pos' (fun i _ => form_nonneg (M.pos h).inv.inv _) ⟨l, mem_univ _, ?_⟩)
    have := (M.pos h).inv.inv.dotProduct_mulVec_pos hg; rwa [star_trivial] at this
  set η : H → ℝ := fun h => min (sure g (M.C h)⁻¹) (1 / ((β + 1) * (M.C h).trace)) with hη
  have p0 : ∀ h, 0 < η h := fun h => lt_min (s0 h) (by have := t0 h; positivity)
  have mt : Measurable fun h => (M.C h).trace := Finset.measurable_sum _ fun i _ => meas_entry M.mC i i
  have mη : Measurable η := doubt_meas.min ((mt.const_mul _).const_div _)
  have mf : ∀ m u, Measurable fun h => ENNReal.ofReal (count_done B M top g o₀ m h u) := fun m u => by
    have m1 : Measurable fun h => (then_known B M o₀ h u)⁻¹ := meas_inv (meas_matrix fun i j => (meas_entry (meas_inv M.mC) i j).add_const _)
    have m2 : Measurable fun h => sure g (then_known B M o₀ h u) := (Finset.measurable_sum _ fun l _ => meas_dot measurable_const (meas_mulVec m1 measurable_const)).const_mul _
    exact (((R.mtop.comp M.mmean).sub ((meas_dot measurable_const M.mmean).sub measurable_const)).add (m2.const_mul _)).ennreal_ofReal
  have nn : ∀ m h u, 0 ≤ count_done B M top g o₀ m h u := fun m h u => add_nonneg (sub_nonneg.2 (R.up _ _)) (mul_nonneg (by positivity) (PricedEpisodes.doubt_nonneg (known_pos h u)))
  have ex : ∀ m h, ∃ i, ENNReal.ofReal (count_done B M top g o₀ m h (a i)) ≤ (⨅ i, ENNReal.ofReal (count_done B M top g o₀ m h (a i))) + ENNReal.ofReal (η h) := fun m h => by
    have ht : (⨅ i, ENNReal.ofReal (count_done B M top g o₀ m h (a i))) ≠ ⊤ := ((iInf_le (fun i => ENNReal.ofReal (count_done B M top g o₀ m h (a i))) 0).trans_lt ENNReal.ofReal_lt_top).ne
    obtain ⟨i, hi⟩ := iInf_lt_iff.1 (ENNReal.lt_add_right ht (ENNReal.ofReal_pos.2 (p0 h)).ne'); exact ⟨i, hi.le⟩
  classical
  refine ⟨η, fun m h => a (Nat.find (ex m h)), ⟨p0, fun h => min_le_left _ _, fun h y => ?_⟩, fun m => ?_, fun m h u => ?_⟩
  · rw [one_form]
    refine le_trans (mul_le_mul_of_nonneg_right ?_ (self_nonneg' y)) (least_known (M.pos h) (t0 h) y)
    have h1 := mul_le_mul_of_nonneg_right (min_le_right (sure g (M.C h)⁻¹) (1 / ((β + 1) * (M.C h).trace))) hβ
    refine h1.trans ?_
    have := t0 h
    rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) this]; nlinarith
  · exact measurable_from_nat.comp (measurable_find (ex m) fun i => measurableSet_le (mf m _) ((Measurable.iInf fun i' => mf m _).add mη.ennreal_ofReal))
  · refine le_of_forall_pos_le_add fun ε hε => ?_
    obtain ⟨i, hi⟩ := dense m h u ε hε
    have h1 := (Nat.find_spec (ex m h)).trans (add_le_add (iInf_le _ i) le_rfl)
    rw [← ENNReal.ofReal_add (nn _ _ _) (p0 h).le, ENNReal.ofReal_le_ofReal_iff (add_nonneg (nn _ _ _) (p0 h).le)] at h1
    linarith
end General

/-! ### The chain is such a body -/

section Chain
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y ρ : ℝ} {S : ℕ}

/-- With more acts than directions there is a pattern over the acts that the places lived don't see. -/
lemma unseen (hS : Fintype.card k < S) (x : ℕ → k → ℝ) : ∃ c : Fin S → ℝ, ∑ l, c l ^ 2 = 1 ∧ ∑ l : Fin S, c l • x l = 0 := by
  set f : (Fin S → ℝ) →ₗ[ℝ] (k → ℝ) := Fintype.linearCombination ℝ fun l : Fin S => x l with hf
  have h1 : LinearMap.ker f ≠ ⊥ := LinearMap.ker_ne_bot_of_finrank_lt (by simpa using hS)
  obtain ⟨c, hc, c0⟩ := (Submodule.ne_bot_iff _).1 h1
  have h2 : ∑ l, c l • x l = 0 := by simpa [hf, Fintype.linearCombination_apply] using hc
  have p : 0 < ∑ l, c l ^ 2 := by
    obtain ⟨l, hl⟩ := Function.ne_iff.1 c0
    exact sum_pos' (fun _ _ => sq_nonneg _) ⟨l, mem_univ _, by have : c l ≠ 0 := hl; positivity⟩
  refine ⟨fun l => c l / √(∑ l, c l ^ 2), ?_, ?_⟩
  · simp only [div_pow, ← sum_div, Real.sq_sqrt p.le]; exact div_self p.ne'
  · simp only [div_eq_inv_mul, mul_smul, ← smul_sum, h2, smul_zero]

/-- The moves that sway the places by `c l • z`. -/
def sway (c : Fin S → ℝ) (z : k → ℝ) (s : Fin S) : k → ℝ := (c s - if h : 0 < (s : ℕ) then c ⟨s - 1, by omega⟩ else 0) • z

lemma sway_place (c : Fin S → ℝ) (z : k → ℝ) (l : ℕ) : ∀ hl : l < S, place (sway c z) l = c ⟨l, hl⟩ • z := by
  induction l with
  | zero =>
    intro hl
    rw [place, sum_eq_single (⟨0, hl⟩ : Fin S)]
    · simp [sway]
    · intro s _ hs
      have : ¬ (s : ℕ) ≤ 0 := fun h => hs (Fin.ext (by simpa using h))
      exact ite_eq_right this
    · simp
  | succ l ih =>
    intro hl
    rw [place_step _ hl, ih (by omega), sway, dite_eq_left (by simp), ← add_smul]
    congr 1; simp

lemma sway_cost (c : Fin S → ℝ) (z : k → ℝ) : ∑ s, sway c z s ⬝ᵥ sway c z s ≤ 4 * (∑ l, c l ^ 2) * (z ⬝ᵥ z) := by
  simp only [sway, smul_dotProduct, dotProduct_smul, smul_eq_mul, ← mul_assoc, ← sum_mul]
  refine mul_le_mul_of_nonneg_right ?_ (self_nonneg' z)
  set d : Fin S → ℝ := fun s => if h : 0 < (s : ℕ) then c ⟨s - 1, by omega⟩ else 0 with hd
  have h1 : ∑ s, d s ^ 2 ≤ ∑ l, c l ^ 2 := by
    rcases S with _ | S
    · simp
    rw [Fin.sum_univ_succ, Fin.sum_univ_castSucc (fun l => c l ^ 2)]
    have e : ∀ s : Fin S, d s.succ = c s.castSucc := fun s => by simp only [hd]; rw [dite_eq_left (by simp)]; congr 1
    simp only [e]
    have : d 0 = 0 := by simp [hd]
    rw [this]; nlinarith [sq_nonneg (c (Fin.last S))]
  calc _ ≤ ∑ s, (2 * c s ^ 2 + 2 * d s ^ 2) := sum_le_sum fun s _ => by simp only [hd]; nlinarith [sq_nonneg (c s + d s)]
    _ ≤ _ := by rw [sum_add_distrib, ← mul_sum, ← mul_sum]; linarith

lemma place_add (u u' : Fin S → k → ℝ) (a : ℝ) (l) : place (u + a • u') l = place u l + a • place u' l := by
  simp only [place, smul_sum, ← sum_add_distrib]; exact Finset.sum_congr rfl fun s _ => by split_ifs <;> simp

/-- **A chain of more places than directions is in the class**, with `c = 4 S²`: the parts are the places, each beside the best one. -/
theorem chain_asks (hY : 0 < Y) (hρ : 0 < ρ) (hS : Fintype.card k < S) :
    Asks (chain S ρ : Body k _ _ S) Y (crown S ρ) (fun w u o => apart (chain S ρ) Y (go ρ w) u o) () (4 * S ^ 2) (1 / (2 * ρ * Y ^ 2)) where
  hc := by positivity
  hβ := by positivity
  one _ := rfl
  best m := ⟨go ρ m, by have := chain_loss (S := S) hρ m (go ρ m); simp at this; linarith⟩
  parts w u := by
    set z : ℕ → k → ℝ := place (u - go ρ w) with hz
    refine ⟨S, fun l => 2 * ρ * (z l ⬝ᵥ z l), fun l => (Y ^ 2)⁻¹ • vecMulVec (z l) (z l), fun i _ => ⟨mul_nonneg (by positivity) (self_nonneg' _), ?_, fun y => ?_, fun m u₀ t ht => ?_⟩, ?_, fun y => ?_⟩
    · have := sum_psd ({i} : Finset ℕ) z (by positivity : 0 ≤ (Y ^ 2)⁻¹); simpa using this
    · rw [one_form, smul_mulVec, dotProduct_smul, form_vec, smul_eq_mul]
      have h1 : (z i ⬝ᵥ y) ^ 2 ≤ (z i ⬝ᵥ z i) * (y ⬝ᵥ y) := by simpa only [dotProduct, sq] using sum_mul_sq_le_sq_mul_sq univ (z i) y
      refine (mul_le_mul_of_nonneg_left h1 (by positivity)).trans (le_of_eq ?_)
      field_simp
    · obtain ⟨c, c1, c2⟩ := unseen hS (place u₀)
      -- to the side where the moves cost no more
      set A := ∑ s, (u₀ s - go ρ m s) ⬝ᵥ sway c (z i) s with hA
      obtain ⟨ε, e1, e2⟩ : ∃ ε : ℝ, ε ^ 2 = 1 ∧ ε * A ≤ 0 := by
        rcases le_total A 0 with h | h
        · exact ⟨1, by norm_num, by linarith⟩
        · exact ⟨-1, by norm_num, by linarith⟩
      have st := Real.sq_sqrt ht.le
      refine ⟨u₀ + (ε * √t) • sway c (z i), ?_, fun y => ?_⟩
      · rw [chain_loss hρ, chain_loss hρ]
        have e : ∑ s, ((u₀ + (ε * √t) • sway c (z i)) s - go ρ m s) ⬝ᵥ ((u₀ + (ε * √t) • sway c (z i)) s - go ρ m s) = ∑ s, (u₀ s - go ρ m s) ⬝ᵥ (u₀ s - go ρ m s) + 2 * √t * (ε * A) + ε ^ 2 * √t ^ 2 * ∑ s, sway c (z i) s ⬝ᵥ sway c (z i) s := by
          rw [hA, mul_sum, mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
          refine Finset.sum_congr rfl fun s _ => ?_
          have : (u₀ + (ε * √t) • sway c (z i)) s - go ρ m s = (u₀ s - go ρ m s) + (ε * √t) • sway c (z i) s := by simp only [Pi.add_apply, Pi.smul_apply]; abel
          rw [this]
          simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm (sway c (z i) s) (u₀ s - go ρ m s)]; ring
        rw [e, e1, st]
        have h1 := sway_cost c (z i)
        rw [c1] at h1
        have h2 : 2 * √t * (ε * A) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) e2
        have h3 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ ρ / 2 * t)
        nlinarith
      · have e : ∀ l : Fin S, (place (u₀ + (ε * √t) • sway c (z i)) l ⬝ᵥ y) ^ 2 = (place u₀ l ⬝ᵥ y) ^ 2 + 2 * (ε * √t) * (z i ⬝ᵥ y) * (c l * (place u₀ l ⬝ᵥ y)) + t * (z i ⬝ᵥ y) ^ 2 * c l ^ 2 := fun l => by
          rw [place_add, sway_place c (z i) l l.2, add_dotProduct, smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul]
          linear_combination (c l * (z i ⬝ᵥ y)) ^ 2 * (√t ^ 2 * e1 + st)
        have c3 : ∑ l : Fin S, c l * (place u₀ l ⬝ᵥ y) = 0 := by
          have := congrArg (· ⬝ᵥ y) c2; simpa only [sum_dotProduct, smul_dotProduct, smul_eq_mul, zero_dotProduct] using this
        rw [add_mulVec, dotProduct_add, Body.told, Body.told, form_sum, form_sum, smul_mulVec, smul_mulVec, dotProduct_smul, dotProduct_smul, form_vec]
        simp only [chain, sum_range]
        simp only [e, sum_add_distrib, ← mul_sum, c1, c3, smul_eq_mul]
        exact le_of_eq (by ring)
    · rw [← mul_sum, chain_loss hρ]
      have h1 := mul_le_mul_of_nonneg_left (places_le (u - go ρ w)) (by positivity : 0 ≤ 2 * ρ)
      refine h1.trans (le_of_eq ?_)
      simp only [Pi.sub_apply]; ring
    · exact le_of_eq (by simp only [LeastPlan.apart, chain, place_sub, hz])

lemma ways_near (hρ : 0 < ρ) (M : Mind k H Y) (m : ℕ) (h : H) : Continuous fun u => count_done (chain S ρ) M (crown S ρ) (rays S ρ) () m h u := by
  have c1 : ∀ l, Continuous fun u : Fin S → k → ℝ => place u l := fun l => continuous_finsetSum _ fun s _ => by split_ifs <;> fun_prop
  have cd : ∀ {f f' : (Fin S → k → ℝ) → k → ℝ}, Continuous f → Continuous f' → Continuous fun u => f u ⬝ᵥ f' u := fun h h' => continuous_finsetSum _ fun i _ => ((continuous_apply i).comp h).mul ((continuous_apply i).comp h')
  have c2 : Continuous fun u : Fin S → k → ℝ => then_known (chain S ρ) M () h u := by
    refine continuous_matrix fun i j => ?_
    simp only [then_known, Body.told, chain, Matrix.add_apply, Matrix.sum_apply, Matrix.smul_apply, vecMulVec_apply]
    have hh : ∀ l, Continuous fun u : Fin S → k → ℝ => (Y ^ 2)⁻¹ • (place u l i * place u l j) := fun l => by
      have h1 : Continuous fun u : Fin S → k → ℝ => place u l i := (continuous_apply i).comp (c1 l)
      have h2 : Continuous fun u : Fin S → k → ℝ => place u l j := (continuous_apply j).comp (c1 l)
      exact continuous_const.mul (h1.mul h2)
    have hs : Continuous fun u : Fin S → k → ℝ => ∑ l ∈ range S, (Y ^ 2)⁻¹ • (place u l i * place u l j) := continuous_finsetSum _ fun l _ => hh l
    exact continuous_const.add hs
  have c3 : Continuous fun u : Fin S → k → ℝ => (then_known (chain S ρ) M () h u)⁻¹ := by
    have e : ∀ u : Fin S → k → ℝ, (then_known (chain S ρ) M () h u)⁻¹ = (then_known (chain S ρ) M () h u).det⁻¹ • (then_known (chain S ρ) M () h u).adjugate := fun u => by rw [Matrix.inv_def, Ring.inverse_eq_inv']
    simp only [e]
    exact (c2.matrix_det.inv₀ fun u => (known_pos h u).det_pos.ne').smul c2.matrix_adjugate
  have e : ∀ u, crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) u = ρ / 2 * ∑ s, (u s - go ρ (M.mean h) s) ⬝ᵥ (u s - go ρ (M.mean h) s) := chain_loss hρ _
  simp only [count_done, e]
  refine (Continuous.const_mul (continuous_finsetSum _ fun s _ => cd ((continuous_apply s).sub continuous_const) ((continuous_apply s).sub continuous_const)) _).add (Continuous.const_mul (Continuous.const_mul (continuous_finsetSum _ fun l _ => cd continuous_const (Continuous.matrix_mulVec c3 continuous_const)) _) _)

/-- In a chain there is such an agent. -/
lemma chain_has [Nonempty k] (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS : Fintype.card k < S) :
    ∃ η act, Close M (rays S ρ) (1 / (2 * ρ * Y ^ 2)) η ∧ (∀ m, Measurable (act m)) ∧ Nearly (chain S ρ) M (crown S ρ) (rays S ρ) () η act := by
  have hS0 : 0 < S := by omega
  obtain ⟨j⟩ := ‹Nonempty k›
  have g0 : rays S ρ j ≠ 0 := fun e => by
    have := congrFun e j
    simp only [rays, Pi.single_eq_same, Pi.zero_apply] at this
    exact (Real.sqrt_pos.2 (reach_pos hρ hS0)).ne' this
  refine there_is (o₀ := ()) M (chain_bends hρ) (by positivity) g0 (TopologicalSpace.denseSeq (Fin S → k → ℝ)) fun m h u ε hε => ?_
  obtain ⟨i, hi⟩ := (TopologicalSpace.denseRange_denseSeq (Fin S → k → ℝ)).exists_mem_open ((isOpen_Iio (a := count_done (chain S ρ) M (crown S ρ) (rays S ρ) () m h u + ε)).preimage (ways_near hρ M m h)) ⟨u, by simpa using hε⟩
  exact ⟨i, le_of_lt hi⟩

/-- **In a chain there is one agent, not told how long it lives, that for every `N`, from every belief and mean, is within `15 (1 + 48 S² (1 + log N))` of any agent.** -/
theorem chain_done [Nonempty k] (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS : Fintype.card k < S) :
    ∃ act : ℕ → H → Fin S → k → ℝ, (∀ m, Measurable (act m)) ∧ ∀ N, 0 < N → ∀ σ' : ℕ → H → Fin S → k → ℝ, (∀ n, Measurable (σ' n)) → ∀ h,
      ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (run act N) N w h ≤ ENNReal.ofReal (15 * (1 + 48 * S ^ 2 * (1 + Real.log N))) * ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) σ' N w h := by
  obtain ⟨η, act, h1, h2, h3⟩ := chain_has M hY hρ hS
  refine ⟨act, h2, fun N hN σ' hσ' h => (by_done (chain_bends hρ) (chain_beside (Y := Y)) (chain_asks hY hρ hS) hY h1 h2 h3 hN hσ' h).trans (le_of_eq ?_)⟩
  congr 2; ring
end Chain

/-! ### When the log goes -/

section Late
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L N K : ℕ} {Y κ c β lam s : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F : (k → ℝ) → Matrix k k ℝ} {Δ : (k → ℝ) → U → O → Matrix k k ℝ} {o₀ : O} {η : H → ℝ} {act : ℕ → H → U} {σ σ' : ℕ → H → U}

/-- What isn't known, over the last `K` episodes. -/
noncomputable def late (g : ι → k → ℝ) (M : Mind k H Y) (K : ℕ) (m : ℕ) (_ : k → ℝ) (h : H) : ℝ≥0∞ := if m < K then ENNReal.ofReal (sure g (M.C h)⁻¹) else 0

lemma late_meas (n) : Measurable fun p : (k → ℝ) × H => late g M K n p.1 p.2 := by
  unfold late; split_ifs
  · exact (doubt_meas.comp measurable_snd).ennreal_ofReal
  · exact measurable_const

lemma own_late (D : Beside B Y F Δ) (hY : 0 < Y) (w : k → ℝ) (n) (hK : K ≤ n) : ∀ (h : H) (r : ℕ → H), Life B M σ n h r → (∀ j < n, ∀ o, ∑ m ∈ range (min j K), (fall g (M.C (r m))⁻¹ * Δ w (σ j (r j)) o).trace ≤ lam * (top w - B.pay w (σ j (r j)))) →
    ∑ m ∈ range K, (fall g (M.C (r m))⁻¹ * ((4 : ℝ) • (M.C h)⁻¹ + (2 * (n - 1 - m : ℕ) : ℝ) • F w)).trace ≤ 4 * ∑ m ∈ range K, sure g (M.C (r m))⁻¹ + 4 * lam * ∑ j ∈ range n, (top w - B.pay w (σ j (r j))) := by
  induction n, hK using Nat.le_induction with
  | base => exact fun h r hr hp => own_life D hY w K h r hr fun j hj o => by have := hp j hj o; rwa [min_eq_left hj.le] at this
  | succ n hn ih =>
    rintro h r ⟨rfl, o, h', _, hg, hl⟩ hp
    have h1 := ih h' r hl fun j hj => hp j (by omega)
    have h2 := hp n (by omega) o
    rw [min_eq_right hn] at h2
    rw [goes_told B M hY _ o L _ h' hg] at h1
    rw [sum_range_succ (fun j => top w - B.pay w (σ j (r j)))]
    have h5 : ∀ m ∈ range K, (fall g (M.C (r m))⁻¹ * ((4 : ℝ) • (M.C (r n))⁻¹ + (2 * (n + 1 - 1 - m : ℕ) : ℝ) • F w)).trace ≤
        (fall g (M.C (r m))⁻¹ * ((4 : ℝ) • ((M.C (r n))⁻¹ + B.told Y L (σ n (r n)) o) + (2 * (n - 1 - m : ℕ) : ℝ) • F w)).trace + 4 * (fall g (M.C (r m))⁻¹ * Δ w (σ n (r n)) o).trace := fun m hm => by
      have h6 := asks_under (fall_shape (g := g) (M.C (r m))⁻¹) (D.less w (σ n (r n)) o)
      have e : ((n + 1 - 1 - m : ℕ) : ℝ) = (n - 1 - m : ℕ) + 1 := by have := mem_range.1 hm; exact_mod_cast (by omega : n + 1 - 1 - m = n - 1 - m + 1)
      rw [e]
      simp only [mul_add, smul_add, trace_add, mul_smul_comm, trace_smul, smul_eq_mul] at h6 ⊢
      linarith
    have h7 := sum_le_sum h5
    rw [sum_add_distrib, ← mul_sum] at h7
    linarith

lemma cut (n) (hK : K ≤ n) (f : ℕ → ℝ) : ∑ m ∈ range n, (if m < K then f m else 0) = ∑ m ∈ range K, f m := by
  rw [← sum_filter]; congr 1; ext m; simp only [mem_filter, mem_range]; omega

/-- The floor under what isn't known late, by any agent. -/
lemma late_le (R : Bends B top g κ) (D : Beside B Y F Δ) (hY : 0 < Y) (hl : 0 ≤ lam) (hs1 : 0 ≤ 2 * s - 4 * s ^ 2) (hσ : ∀ n, Measurable (σ n)) (hσ' : ∀ n, Measurable (σ' n)) (hK : K ≤ N) {h}
    (hp : ∀ r, Life B M σ N h r → ∀ n < N, ∀ w u o, ∑ m ∈ range (min n K), (fall g (M.C (r m))⁻¹ * Δ w u o).trace ≤ lam * (top w - B.pay w u)) :
    ENNReal.ofReal (2 * s - 4 * s ^ 2) * (∫⁻ w, M.bel h w * count B M (late g M K) σ N w h) ≤ ENNReal.ofReal (1 + 2 * lam * s ^ 2) * (∫⁻ w, M.bel h w * B.lose M top σ' N w h) + ENNReal.ofReal (4 * lam * s ^ 2) * ∫⁻ w, M.bel h w * B.lose M top σ N w h := by
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have b := M.bel_meas h
  have ml := loss_meas (B := B) R hσ
  have h1 : ∀ w, ENNReal.ofReal (2 * s - 4 * s ^ 2) * count B M (late g M K) σ N w h ≤ count B M (owes B M top g (2 * lam * s ^ 2) σ') σ' N w h + ENNReal.ofReal (4 * lam * s ^ 2) * B.lose M top σ N w h := fun w => by
    have h2 := count_lives B M (σ := σ) (f := fun m w h => ENNReal.ofReal (2 * s - 4 * s ^ 2) * late g M K m w h) (g := fun m w h => ENNReal.ofReal (4 * lam * s ^ 2) * ENNReal.ofReal (top w - B.pay w (σ m h))) hY w (count B M (owes B M top g (2 * lam * s ^ 2) σ') σ' N w h) N 0 0 h fun r hr => by
      set Z : ℕ → Matrix k k ℝ := fun m => if m < K then s ^ 2 • fall g (M.C (r m))⁻¹ else 0 with hZ
      set a : ℕ → ℝ := fun m => if m < K then 2 * s * sure g (M.C (r m))⁻¹ else 0 with ha
      have ht := tested (M := M) (σ := σ') (a := a) (Z := Z) R D hY (by positivity : 0 ≤ 2 * lam * s ^ 2) w (fun m => by
          simp only [hZ]; split_ifs
          · exact ⟨fun l => ((M.C (r m))⁻¹)⁻¹ *ᵥ g l, s ^ 2 * (1 / 2), by positivity, by rw [fall, smul_smul]⟩
          · exact ⟨0, 0, le_rfl, by simp⟩)
        (fun m P hP => by
          simp only [hZ, ha]; split_ifs
          · exact scaled_line hP s
          · rw [zero_mul, trace_zero, add_zero]; exact PricedEpisodes.doubt_nonneg hP) (N := N) (fun n hn u o => by
          have := mul_le_mul_of_nonneg_left (hp r hr n hn w u o) (by positivity : 0 ≤ 2 * s ^ 2)
          have e : ∑ m ∈ range n, (Z m * Δ w u o).trace = s ^ 2 * ∑ m ∈ range (min n K), (fall g (M.C (r m))⁻¹ * Δ w u o).trace := by
            rw [mul_sum, ← cut n (min_le_left n K) fun m => s ^ 2 * (fall g (M.C (r m))⁻¹ * Δ w u o).trace]
            refine Finset.sum_congr rfl fun m hm => ?_
            have := mem_range.1 hm
            simp only [hZ, lt_min_iff, this, true_and]; split_ifs <;> simp
          rw [e]; linarith) N le_rfl h
      have ho := own_late D hY w N hK h r hr fun j hj o => hp r hr j hj w _ o
      have l0 : ∀ j, 0 ≤ top w - B.pay w (σ j (r j)) := fun j => sub_nonneg.2 (R.up _ _)
      have p0 : ∀ m, 0 ≤ (fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace := fun m => by
        rw [fall_asks]; exact mul_nonneg (by norm_num) (sum_nonneg fun l _ => form_nonneg (M.pos h).inv _)
      have e0 : ∑ m ∈ range N, late g M K m w (r m) = ENNReal.ofReal (∑ m ∈ range K, sure g (M.C (r m))⁻¹) := by
        rw [← cut N hK, ENNReal.ofReal_sum_of_nonneg fun m _ => by split_ifs <;> [exact sure_nn _; exact le_rfl]]
        exact Finset.sum_congr rfl fun m _ => by simp only [late]; split_ifs <;> simp
      rw [zero_add, add_zero, ← mul_sum, ← mul_sum, e0, ← ENNReal.ofReal_sum_of_nonneg fun m _ => l0 m, ← ENNReal.ofReal_mul hs1, ← ENNReal.ofReal_mul (by positivity)]
      refine (ENNReal.ofReal_le_ofReal ?_).trans (ENNReal.ofReal_add_le.trans (add_le_add ht le_rfl))
      have e : ∑ m ∈ range N, (a m - (Z m * ((M.C h)⁻¹ + (2 * (N - 1 - m : ℕ) : ℝ) • F w)).trace) =
          2 * s * ∑ m ∈ range K, sure g (M.C (r m))⁻¹ - s ^ 2 * (∑ m ∈ range K, (fall g (M.C (r m))⁻¹ * ((4 : ℝ) • (M.C h)⁻¹ + (2 * (N - 1 - m : ℕ) : ℝ) • F w)).trace - 3 * ∑ m ∈ range K, (fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace) := by
        rw [mul_sum (a := 3), ← sum_sub_distrib, mul_sum (a := s ^ 2), mul_sum, ← sum_sub_distrib, ← cut N hK]
        refine Finset.sum_congr rfl fun m _ => ?_
        simp only [ha, hZ]; split_ifs
        · simp only [smul_mul_assoc, mul_add, trace_add, mul_smul_comm, trace_smul, smul_eq_mul]; ring
        · simp
      have h3 : 0 ≤ ∑ m ∈ range K, (fall g (M.C (r m))⁻¹ * (M.C h)⁻¹).trace := sum_nonneg fun m _ => p0 m
      have h4 := mul_le_mul_of_nonneg_left ho (sq_nonneg s)
      have h5 := mul_nonneg (sq_nonneg s) h3
      rw [e]; nlinarith
    rw [zero_add, add_zero, count_mul B M late_meas hσ, count_mul B M ml hσ, ← lose_count] at h2
    exact h2
  have m1 : Measurable fun w => M.bel h w * count B M (late g M K) σ N w h := b.mul ((count_meas B M late_meas hσ N).comp mh)
  have m2 : Measurable fun w => M.bel h w * B.lose M top σ N w h := b.mul ((B.lose_meas M R.mtop hσ N).comp mh)
  rw [← lintegral_const_mul _ m1]
  refine le_trans ?_ (add_le_add (owes_all R hY (by positivity) hσ' N h) le_rfl)
  rw [← lintegral_const_mul _ m2, ← lintegral_add_right _ (m2.const_mul _)]
  refine lintegral_mono fun w => ?_
  rw [mul_left_comm, mul_left_comm (ENNReal.ofReal (4 * lam * s ^ 2)), ← mul_add]
  exact mul_le_mul_right (h1 w) _

/-- The first `n` of `n + K` episodes are lived as `n` are. -/
lemma early (hY : 0 < Y) (n) : count B M (fun m _ h => if m < K then 0 else ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act (n + K)) (n + K) = count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (run act n) n := by
  have h1 : ∀ (σ : ℕ → H → U) n, count B M (fun m _ h => if m < K then 0 else ENNReal.ofReal (sure g (M.C h)⁻¹)) σ (n + K) = count B M (fun _ _ h => ENNReal.ofReal (sure g (M.C h)⁻¹)) (fun j => σ (j + K)) n := fun σ n => by
    induction n with
    | zero => funext w h; rw [Nat.zero_add]; exact count_none B M hY K (fun m hm w h => ite_eq_left hm) w h
    | succ n ih =>
      funext w h
      rw [Nat.add_right_comm, count, ih, count, ite_eq_right (by omega)]
  rw [h1]
  congr 1; funext j; rw [run, run]; congr 1; omega

lemma unknown_split (hY : 0 < Y) (ha : ∀ n, Measurable (act n)) (n h) : unknown B M g (run act (n + K)) (n + K) h = unknown B M g (run act n) n h + ∫⁻ w, M.bel h w * count B M (late g M K) (run act (n + K)) (n + K) w h := by
  have mh : Measurable fun w : k → ℝ => (w, h) := measurable_id.prodMk measurable_const
  have me : ∀ m, Measurable fun p : (k → ℝ) × H => (fun m (_ : k → ℝ) h => if m < K then 0 else ENNReal.ofReal (sure g (M.C h)⁻¹) : ℕ → (k → ℝ) → H → ℝ≥0∞) m p.1 p.2 := fun m => by
    by_cases hm : m < K
    · simp only [hm, ite_true]; exact measurable_const
    · simp only [hm, ite_false]; exact (doubt_meas.comp measurable_snd).ennreal_ofReal
  have h1 := count_add B M (σ := run act (n + K)) (f := fun m _ h => if m < K then 0 else ENNReal.ofReal (sure g (M.C h)⁻¹)) (g := late g M K) me (fun _ => ha _) (n + K)
  have e : (fun m (w : k → ℝ) h => (if m < K then 0 else ENNReal.ofReal (sure g (M.C h)⁻¹)) + late g M K m w h) = fun _ (_ : k → ℝ) h => ENNReal.ofReal (sure g (M.C h)⁻¹) := by
    funext m w h; simp only [late]; split_ifs <;> simp
  rw [e] at h1
  rw [unknown, h1, unknown, ← early hY n]
  simp only [mul_add]
  exact lintegral_add_left ((M.bel_meas h).mul ((count_meas B M me (fun _ => ha _) (n + K)).comp mh)) _
end Late

section Doubling
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y κ c β : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F : (k → ℝ) → Matrix k k ℝ} {Δ : (k → ℝ) → U → O → Matrix k k ℝ} {o₀ : O} {η : H → ℝ} {act : ℕ → H → U}

/-- The arithmetic of a doubling: roots add. -/
lemma climb {a b S l : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hS : 0 ≤ S) (hl : 0 ≤ l) (h : ∀ s, 0 < s → s * (4 + l) ≤ 1 → s * S ≤ 2 * b ^ 2 + l * s ^ 2 * a ^ 2) : a ^ 2 + S ≤ (a + (5 + l) * b) ^ 2 := by
  have k0 : 0 < 4 + l := by linarith
  have ab := mul_nonneg ha hb
  rcases hb.eq_or_lt with rfl | b0
  · have : S ≤ 0 := by
      by_contra hc
      rw [not_le] at hc
      set s := min (1 / (4 + l)) (S / (2 * (l * a ^ 2 + 1))) with hs
      have s0 : 0 < s := lt_min (by positivity) (by positivity)
      have h1 := h s s0 (by have := min_le_left (1 / (4 + l)) (S / (2 * (l * a ^ 2 + 1))); rw [← le_div_iff₀ k0]; exact this)
      have h2 : s * (2 * (l * a ^ 2 + 1)) ≤ S := by rw [← le_div_iff₀ (by positivity)]; exact min_le_right _ _
      have h3 : S ≤ l * s * a ^ 2 := by
        have : s * S ≤ s * (l * s * a ^ 2) := by linarith
        exact le_of_mul_le_mul_left this s0
      nlinarith
    nlinarith
  rcases le_total (b * (4 + l)) a with h1 | h1
  · have a0 : 0 < a := lt_of_lt_of_le (by positivity) h1
    have h2 := h (b / a) (by positivity) (by rw [div_mul_eq_mul_div, div_le_one a0]; exact h1)
    have e : 2 * b ^ 2 + l * (b / a) ^ 2 * a ^ 2 = (2 + l) * b ^ 2 := by field_simp
    rw [e, div_mul_eq_mul_div, div_le_iff₀ a0] at h2
    have h3 : S ≤ (2 + l) * b * a := le_of_mul_le_mul_left (by linarith : b * S ≤ b * ((2 + l) * b * a)) b0
    nlinarith [mul_nonneg hl ab, sq_nonneg ((5 + l) * b)]
  · have h2 := h (1 / (4 + l)) (by positivity) (by rw [one_div_mul_cancel k0.ne'])
    have e : S = (4 + l) * (1 / (4 + l) * S) := by field_simp
    have h3 := mul_le_mul_of_nonneg_left h2 k0.le
    rw [← e] at h3
    have e2 : (4 + l) * (2 * b ^ 2 + l * (1 / (4 + l)) ^ 2 * a ^ 2) = 2 * (4 + l) * b ^ 2 + l / (4 + l) * a ^ 2 := by field_simp
    rw [e2] at h3
    have h4 : l / (4 + l) * a ^ 2 ≤ a ^ 2 := by rw [div_mul_eq_mul_div, div_le_iff₀ k0]; nlinarith [sq_nonneg a]
    have h5 : a ^ 2 ≤ (b * (4 + l)) ^ 2 := pow_le_pow_left₀ ha h1 2
    nlinarith [mul_nonneg hl ab, mul_nonneg hl (sq_nonneg b)]

/-- What the agent loses, by what it doesn't know. -/
lemma done_loses (R : Bends B top g κ) (A : Asks B Y top Δ o₀ c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g o₀ η act) (N : ℕ) (h : H) :
    ∫⁻ w, M.bel h w * B.lose M top (run act N) N w h ≤ ENNReal.ofReal (κ + 2) * unknown B M g (run act N) N h := by
  have := R.hκ
  refine (lose_split (σ := run act N) R hY (fun n => ha _) h).trans ((add_le_add (done_gives R A hY hη ha hn N h) le_rfl).trans (le_of_eq ?_))
  rw [← add_mul, ← ENNReal.ofReal_add (by norm_num) (by linarith), add_comm]

/-- From `K` episodes to twice as many: the root of what isn't known grows by no more than the root of what SOME agent loses in the longer life. -/
lemma double (R : Bends B top g κ) (D : Beside B Y F Δ) (A : Asks B Y top Δ o₀ c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g o₀ η act) {K : ℕ} (hK : 0 < K)
    {σ' : ℕ → H → U} (hσ' : ∀ n, Measurable (σ' n)) (h : H) {b : ℝ} (hb : 0 ≤ b) (hv : ∫⁻ w, M.bel h w * B.lose M top σ' (K + K) w h ≤ ENNReal.ofReal (b ^ 2)) :
    √(unknown B M g (run act (K + K)) (K + K) h).toReal ≤ √(unknown B M g (run act K) K h).toReal + (5 + 16 * c * (κ + 2)) * b := by
  have hκ := R.hκ
  have c0 := A.hc
  set S := ∫⁻ w, M.bel h w * count B M (late g M K) (run act (K + K)) (K + K) w h with hS
  have e := unknown_split (B := B) (M := M) (g := g) (K := K) hY ha K h
  have Uf := unknown_ne (B := B) (g := g) (σ := run act K) M hY K h
  have Uf2 := unknown_ne (B := B) (g := g) (σ := run act (K + K)) M hY (K + K) h
  have Sf : S ≠ ⊤ := fun hs => Uf2 (by rw [e, ← hS, hs, add_top])
  set u := (unknown B M g (run act K) K h).toReal with hu
  have eu : unknown B M g (run act K) K h = ENNReal.ofReal u := (ENNReal.ofReal_toReal Uf).symm
  have u0 : 0 ≤ u := ENNReal.toReal_nonneg
  obtain ⟨S', eS', S0, eS⟩ : ∃ S', S' = S.toReal ∧ 0 ≤ S' ∧ S = ENNReal.ofReal S' := ⟨_, rfl, ENNReal.toReal_nonneg, (ENNReal.ofReal_toReal Sf).symm⟩
  have hp : ∀ r, Life B M (run act (K + K)) (K + K) h r → ∀ n < K + K, ∀ w u o, ∑ m ∈ range (min n K), (fall g (M.C (r m))⁻¹ * Δ w u o).trace ≤ 4 * c * (top w - B.pay w u) := fun r hr n hnN w u o => by
    rw [A.one o]
    have l0 : 0 ≤ top w - B.pay w u := sub_nonneg.2 (R.up w u)
    have K0 : (0 : ℝ) < K := by exact_mod_cast hK
    have h1 : ∀ m ∈ range (min n K), (fall g (M.C (r m))⁻¹ * Δ w u o₀).trace ≤ 4 * c * (top w - B.pay w u) / K := fun m hm => by
      have hm := lt_min_iff.1 (mem_range.1 hm)
      have h2 := price_held A hη hn (K + K - 1 - (m + 1)) (r (m + 1)) w u
      rw [life_next hY A.one _ h r hr m (by omega)]
      have e : ((K + K - 1 - (m + 1) : ℕ) : ℝ) + 1 = (K + K - 1 - m : ℕ) := by exact_mod_cast (by omega : K + K - 1 - (m + 1) + 1 = K + K - 1 - m)
      have p : (K : ℝ) ≤ (K + K - 1 - m : ℕ) := by exact_mod_cast (by omega : K ≤ K + K - 1 - m)
      rw [e] at h2
      have h3 : (fall g (then_known B M o₀ (r (m + 1)) (run act (K + K) (m + 1) (r (m + 1)))) * Δ w u o₀).trace ≤ 4 * c * (top w - B.pay w u) / (K + K - 1 - m : ℕ) := by rw [le_div_iff₀ (K0.trans_le p), mul_comm]; exact h2
      exact h3.trans (div_le_div_of_nonneg_left (by positivity) K0 p)
    refine (sum_le_card_nsmul _ _ _ h1).trans ?_
    rw [card_range, nsmul_eq_mul]
    have : ((min n K : ℕ) : ℝ) ≤ K := by exact_mod_cast min_le_right _ _
    refine (mul_le_mul_of_nonneg_right this (by positivity)).trans (le_of_eq (by field_simp))
  have key := climb (a := √u) (b := b) (S := S') (l := 16 * c * (κ + 2)) (Real.sqrt_nonneg _) hb S0 (by positivity) fun s s0 s1 => by
    have cs : 0 ≤ c * (κ + 2) * s ^ 2 := by positivity
    have ss : 0 ≤ c * (κ + 2) * s := by positivity
    have s2 : 4 * s ≤ 1 := by nlinarith
    have q0 : 0 ≤ 2 * s - 4 * s ^ 2 := by nlinarith
    have h1 := late_le (σ := run act (K + K)) (K := K) (N := K + K) (s := s) R D hY (by positivity) q0 (fun _ => ha _) hσ' (by omega) hp
    have h2 := done_loses R A hY hη ha hn (K + K) h
    rw [e, ← hS, eu, eS, ← ENNReal.ofReal_add u0 S0, ← ENNReal.ofReal_mul (by linarith)] at h2
    have h3 := h1.trans (add_le_add (mul_le_mul_right hv _) (mul_le_mul_right h2 _))
    rw [← hS, eS, ← ENNReal.ofReal_mul q0, ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity), ENNReal.ofReal_le_ofReal_iff (by positivity)] at h3
    rw [Real.sq_sqrt u0]
    have h4 : 2 * (4 * c) * s ^ 2 ≤ 1 := by
      have : c * s ^ 2 ≤ c * (κ + 2) * s ^ 2 := by nlinarith [mul_nonneg c0 (sq_nonneg s)]
      have : s * (s * (4 + 16 * c * (κ + 2))) ≤ s * 1 := mul_le_mul_of_nonneg_left s1 s0.le
      nlinarith
    have h5 : (1 + 2 * (4 * c) * s ^ 2) * b ^ 2 ≤ 2 * b ^ 2 := mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg b)
    have h6 : s * S' ≤ (2 * s - 4 * s ^ 2 - 16 * c * (κ + 2) * s ^ 2) * S' := mul_le_mul_of_nonneg_right (by nlinarith) S0
    linarith
  rw [Real.sq_sqrt u0] at key
  rw [e, ← hS, ENNReal.toReal_add Uf Sf, ← eS']
  exact (Real.sqrt_le_sqrt key).trans (le_of_eq (Real.sqrt_sq (by positivity)))

/-- **Where the least loss grows with the length of the life the log goes.** If for each `2 ^ i` SOME agent, its own for each, loses no more than `D₀ + E i`, and `E` grows by a factor with each doubling, then the one agent loses at `2 ^ I` a constant times `E I`, and `(I + 1)²` times the `D₀` that doesn't grow. -/
theorem no_log (R : Bends B top g κ) (D : Beside B Y F Δ) (A : Asks B Y top Δ o₀ c β) (hY : 0 < Y) (hη : Close M g β η) (ha : ∀ n, Measurable (act n)) (hn : Nearly B M top g o₀ η act) (h : H)
    {D₀ θ : ℝ} {E : ℕ → ℝ} (hD : 0 ≤ D₀) (hE : ∀ i, 0 ≤ E i) (h0 : 0 ≤ θ) (h1 : θ < 1) (I : ℕ) (grows : ∀ i < I, E i ≤ θ ^ 2 * E (i + 1))
    (some : ∀ i ≤ I, ∃ σ' : ℕ → H → U, (∀ n, Measurable (σ' n)) ∧ ∫⁻ w, M.bel h w * B.lose M top σ' (2 ^ i) w h ≤ ENNReal.ofReal (D₀ + E i)) :
    ∫⁻ w, M.bel h w * B.lose M top (run act (2 ^ I)) (2 ^ I) w h ≤ ENNReal.ofReal (2 * (κ + 2) * (5 + 16 * c * (κ + 2)) ^ 2 * ((I + 1) ^ 2 * D₀ + E I / (1 - θ) ^ 2)) := by
  have hκ := R.hκ
  have c0 := A.hc
  have t0 : 0 < 1 - θ := by linarith
  set C := 5 + 16 * c * (κ + 2) with hC
  have C1 : 1 ≤ C := by have : 0 ≤ 16 * c * (κ + 2) := by positivity
                        linarith
  have root : ∀ x y : ℝ, 0 ≤ x → 0 ≤ y → √(x + y) ≤ √x + √y := fun x y hx hy => by
    rw [Real.sqrt_le_left (by positivity)]
    nlinarith [Real.sq_sqrt hx, Real.sq_sqrt hy, mul_nonneg (Real.sqrt_nonneg x) (Real.sqrt_nonneg y)]
  have key : ∀ i ≤ I, √(unknown B M g (run act (2 ^ i)) (2 ^ i) h).toReal ≤ C * ((i + 1) * √D₀ + √(E i) / (1 - θ)) := fun i => by
    induction i with
    | zero =>
      intro hi
      obtain ⟨σ', m', hv⟩ := some 0 hi
      have a1 := unknown_fin (B := B) (g := g) (σ := run act (2 ^ 0)) M hY 1 h
      have a2 : ENNReal.ofReal (sure g (M.C h)⁻¹) ≤ ENNReal.ofReal (D₀ + E 0) := by
        refine le_trans ?_ hv
        refine (ENNReal.ofReal_le_ofReal ?_).trans ((lacks_ge (M := M) R hY h (σ' 0 h)).trans ?_)
        · have := R.up (M.mean h) (σ' 0 h); exact le_add_of_nonneg_left (sub_nonneg.2 this)
        · exact lintegral_mono fun w => mul_le_mul_right (by rw [pow_zero]; exact le_self_add) _
      rw [Nat.cast_one, one_mul] at a1
      have a3 : (unknown B M g (run act (2 ^ 0)) (2 ^ 0) h).toReal ≤ D₀ + E 0 := ENNReal.toReal_le_of_le_ofReal (add_nonneg hD (hE 0)) (a1.trans a2)
      refine (Real.sqrt_le_sqrt a3).trans ((root _ _ hD (hE 0)).trans ?_)
      have a4 : √(E 0) ≤ √(E 0) / (1 - θ) := by rw [le_div_iff₀ t0]; nlinarith [Real.sqrt_nonneg (E 0)]
      have a5 : 0 ≤ √D₀ + √(E 0) / (1 - θ) := by positivity
      push_cast; nlinarith
    | succ i ih =>
      intro hi
      obtain ⟨σ', m', hv⟩ := some (i + 1) hi
      rw [pow_succ, mul_two] at hv ⊢
      have a1 := double R D A hY hη ha hn (K := 2 ^ i) (by positivity) m' h (b := √(D₀ + E (i + 1))) (Real.sqrt_nonneg _) (by rw [Real.sq_sqrt (add_nonneg hD (hE _))]; exact hv)
      have a2 := ih (by omega)
      have a3 : √(E i) ≤ θ * √(E (i + 1)) := (Real.sqrt_le_sqrt (grows i (by omega))).trans (le_of_eq (by rw [Real.sqrt_mul (sq_nonneg θ), Real.sqrt_sq h0]))
      have a4 := mul_le_mul_of_nonneg_left (root D₀ (E (i + 1)) hD (hE _)) (by linarith : 0 ≤ C)
      have a5 : √(E i) / (1 - θ) ≤ θ * √(E (i + 1)) / (1 - θ) := by gcongr
      have a6 : θ * √(E (i + 1)) / (1 - θ) + √(E (i + 1)) = √(E (i + 1)) / (1 - θ) := by field_simp; ring
      have a7 : (i + 1) * √D₀ + √(E i) / (1 - θ) + (√D₀ + √(E (i + 1))) ≤ (i + 1 + 1) * √D₀ + √(E (i + 1)) / (1 - θ) := by linarith
      have a8 := mul_le_mul_of_nonneg_left a7 (by linarith : 0 ≤ C)
      push_cast; linarith
  have k1 := key I le_rfl
  have Uf := unknown_ne (B := B) (g := g) (σ := run act (2 ^ I)) M hY (2 ^ I) h
  refine (done_loses R A hY hη ha hn (2 ^ I) h).trans ?_
  rw [← ENNReal.ofReal_toReal Uf, ← ENNReal.ofReal_mul (by linarith)]
  refine ENNReal.ofReal_le_ofReal ?_
  have k2 := (Real.sqrt_le_left (by positivity)).1 k1
  have k3 : (C * ((I + 1) * √D₀ + √(E I) / (1 - θ))) ^ 2 ≤ 2 * C ^ 2 * ((I + 1) ^ 2 * D₀ + E I / (1 - θ) ^ 2) := by
    have e1 : ((I + 1) * √D₀) ^ 2 = (I + 1) ^ 2 * D₀ := by rw [mul_pow, Real.sq_sqrt hD]
    have e2 : (√(E I) / (1 - θ)) ^ 2 = E I / (1 - θ) ^ 2 := by rw [div_pow, Real.sq_sqrt (hE I)]
    rw [← e1, ← e2, mul_pow, mul_comm 2 (C ^ 2), mul_assoc]
    exact mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg ((I + 1) * √D₀ - √(E I) / (1 - θ))]) (sq_nonneg C)
  have := mul_le_mul_of_nonneg_left (k2.trans k3) (by linarith : 0 ≤ κ + 2)
  linarith
end Doubling

section Rate
variable {k H : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] {Y ρ : ℝ} {S : ℕ}

/-- What asking once loses, with no other agent beside it: the first doubt, and `√N`. -/
lemma probe_loses (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS0 : 0 < S) (hS : 4 * Fintype.card k ≤ S) (n : ℕ) (h : H) :
    ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (probe M ρ (n + 1)) (n + 1) w h ≤ ENNReal.ofReal (sure (rays S ρ) (M.C h)⁻¹ + 3 * Fintype.card k * Y * S * √((n + 1 : ℕ) * reach S ρ * ρ)) := by
  have hN : 0 < n + 1 := by omega
  have a0 := enough_pos hY hρ hS0 hN
  set a := enough S (n + 1) Y ρ with ha
  set q := √((n + 1 : ℕ) * reach S ρ * ρ) with hq
  have t0 := reach_pos hρ hS0
  have q0 : 0 < q := by positivity
  set σ : ℕ → H → Fin S → k → ℝ := probe M ρ (n + 1) with hσ
  have s0 : σ n h = go ρ (M.mean h) + √(5 * Y ^ 2 * a) • stray S := by simp [hσ, probe, ha]
  have hE : √(5 * Y ^ 2 * a) ^ 2 = 5 * Y ^ 2 * a := Real.sq_sqrt (by positivity)
  have aq : a = S * q / (Y * ρ) := rfl
  -- what it gives away: the one asking
  have g0 : given (chain S ρ) M (crown S ρ) σ (n + 1) h = ENNReal.ofReal (5 / 2 * Fintype.card k * Y * S * q) := by
    have e := count_none (chain S ρ) M hY (σ := σ) (f := fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (σ m h))) n fun m hm w h => by
      rw [chain_loss hρ]; simp [hσ, probe, hm.ne]
    have e' : count (chain S ρ) M (fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (σ m h))) σ n = fun _ _ => 0 := by funext w h; exact e w h
    have e1 : ∀ w, count (chain S ρ) M (fun m _ h => ENNReal.ofReal (crown S ρ (M.mean h) - (chain S ρ).pay (M.mean h) (σ m h))) σ (n + 1) w h = ENNReal.ofReal (ρ / 2 * (Fintype.card k * (5 * Y ^ 2 * a))) := fun w => by
      rw [count, e']
      simp only [tell_same _ M hY, mul_zero, sum_const_zero, add_zero, chain_loss hρ, s0, Pi.add_apply, add_sub_cancel_left, Pi.smul_apply, smul_dotProduct, dotProduct_smul, smul_eq_mul, ← mul_sum, stray_sum hS]
      rw [← mul_assoc √_, ← sq, hE, mul_comm (5 * Y ^ 2 * a)]
    simp only [given, e1]
    rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one h, one_mul, aq]
    congr 1; field_simp
  -- what it doesn't know: all once, and then little
  have u0 : unknown (chain S ρ) M (rays S ρ) σ (n + 1) h ≤ ENNReal.ofReal (sure (rays S ρ) (M.C h)⁻¹ + 1 / 2 * Fintype.card k * Y * S * q) := by
    have b1 : ∀ r, Life (chain S ρ) M σ (n + 1) h r → ∀ m ∈ range n, sure (rays S ρ) (M.C (r m))⁻¹ ≤ reach S ρ * Fintype.card k / (2 * a) := fun r hr m hm => by
      have hk : ∀ y : k → ℝ, a * (y ⬝ᵥ y) ≤ y ⬝ᵥ (M.C (r m))⁻¹ *ᵥ y := fun y => by
        obtain ⟨_, o, h', _, hg, hl⟩ := hr
        refine le_trans ?_ (chain_more M hY σ n h' r hl m (mem_range.1 hm) y)
        rw [goes_told _ M hY _ o S _ h' hg, add_mulVec, dotProduct_add, Body.told, form_sum, s0]
        have h2 := mul_le_mul_of_nonneg_left (stray_tells (ρ := ρ) hS √(5 * Y ^ 2 * a) (M.mean h) y) (by positivity : 0 ≤ (Y ^ 2)⁻¹)
        rw [hE] at h2
        have h3 := form_nonneg (M.pos h).inv y
        have h4 : (Y ^ 2)⁻¹ * (5 * Y ^ 2 * a / 5 * (y ⬝ᵥ y)) = a * (y ⬝ᵥ y) := by field_simp
        rw [h4] at h2
        simp only [chain] at h2 ⊢; linarith
      have hA : (a • (1 : Matrix k k ℝ)).PosDef := PosDef.one.smul a0
      refine (doubt_mono hA (M.pos (r m)).inv fun y => by rw [one_form]; exact hk y).trans (le_of_eq ?_)
      have ei : (a • (1 : Matrix k k ℝ))⁻¹ = a⁻¹ • 1 := Matrix.inv_eq_right_inv (by rw [smul_mul_smul_comm, mul_inv_cancel₀ a0.ne', one_mul, one_smul])
      rw [PricedEpisodes.doubt, ei]
      have : ∀ l : k, rays S ρ l ⬝ᵥ (a⁻¹ • (1 : Matrix k k ℝ)) *ᵥ rays S ρ l = a⁻¹ * reach S ρ := fun l => by
        rw [one_form, rays, single_dotProduct, Pi.single_eq_same, Real.mul_self_sqrt t0.le]
      simp only [this, sum_const, card_univ, nsmul_eq_mul]; field_simp
    have b2 : ∀ w, count (chain S ρ) M (fun _ _ h => ENNReal.ofReal (sure (rays S ρ) (M.C h)⁻¹)) σ (n + 1) w h ≤ ENNReal.ofReal (sure (rays S ρ) (M.C h)⁻¹ + 1 / 2 * Fintype.card k * Y * S * q) := fun w => by
      have := count_lives (chain S ρ) M (σ := σ) (f := fun _ _ h => ENNReal.ofReal (sure (rays S ρ) (M.C h)⁻¹)) (g := fun _ _ _ => 0) hY w (ENNReal.ofReal (sure (rays S ρ) (M.C h)⁻¹ + 1 / 2 * Fintype.card k * Y * S * q)) (n + 1) 0 0 h fun r hr => by
        rw [zero_add, add_zero, sum_const_zero, add_zero, ← ENNReal.ofReal_sum_of_nonneg fun m _ => sure_nn (r m), sum_range_succ, hr.1]
        refine ENNReal.ofReal_le_ofReal ?_
        have b3 := sum_le_card_nsmul _ _ _ (b1 r hr)
        rw [card_range, nsmul_eq_mul] at b3
        have b4 : (n : ℝ) * (reach S ρ * Fintype.card k / (2 * a)) ≤ 1 / 2 * Fintype.card k * Y * S * q := by
          have q2 : q ^ 2 = (n + 1 : ℕ) * reach S ρ * ρ := Real.sq_sqrt (by positivity)
          have S1 : (1 : ℝ) ≤ S := by exact_mod_cast hS0
          have e : ((n + 1 : ℕ) : ℝ) * (reach S ρ * Fintype.card k / (2 * a)) = 1 / 2 * Fintype.card k * Y * q / S := by
            rw [aq]; field_simp; linear_combination (-(Fintype.card k : ℝ)) * q2
          have n1 : (n : ℝ) ≤ (n + 1 : ℕ) := by exact_mod_cast Nat.le_succ n
          refine (mul_le_mul_of_nonneg_right n1 (by positivity)).trans (e.le.trans ?_)
          rw [div_le_iff₀ (by positivity)]
          have : 1 ≤ (S : ℝ) * S := by nlinarith
          have p : 0 ≤ 1 / 2 * Fintype.card k * Y * q := by positivity
          nlinarith [mul_le_mul_of_nonneg_left this p]
        linarith
      have z := count_none (chain S ρ) M hY (σ := σ) (f := fun _ _ _ => 0) (n + 1) (fun _ _ _ _ => rfl) w h
      rw [z] at this; simpa using this
    refine (lintegral_mono fun w => mul_le_mul_right (b2 w) _).trans (le_of_eq ?_)
    rw [lintegral_mul_const _ (M.bel_meas h), M.bel_one, one_mul]
  have h1 := lose_split (M := M) (σ := σ) (N := n + 1) (chain_bends (S := S) (k := k) hρ) hY (fun n => probe_meas M n) h
  rw [ENNReal.ofReal_one, one_mul, g0] at h1
  refine (h1.trans (add_le_add le_rfl u0)).trans ?_
  rw [← ENNReal.ofReal_add (by positivity) (add_nonneg (sure_nn h) (by positivity))]
  exact ENNReal.ofReal_le_ofReal (by linarith)

/-- **In a chain the log stands at the first doubt alone.** The one agent that isn't told `N`, at `N = 2 ^ I`: `√N` as any agent must (`chain_floor`), and `(I + 1)²` times what isn't known at the start, which any agent loses once. -/
theorem chain_rate [Nonempty k] (M : Mind k H Y) (hY : 0 < Y) (hρ : 0 < ρ) (hS : 4 * Fintype.card k ≤ S) :
    ∃ act : ℕ → H → Fin S → k → ℝ, (∀ m, Measurable (act m)) ∧ ∀ (I : ℕ) (h : H),
      ∫⁻ w, M.bel h w * (chain S ρ).lose M (crown S ρ) (run act (2 ^ I)) (2 ^ I) w h ≤
        ENNReal.ofReal (6 * (5 + 192 * S ^ 2) ^ 2 * ((I + 1) ^ 2 * sure (rays S ρ) (M.C h)⁻¹ + 135 * Fintype.card k * Y * S * √((2 ^ I : ℕ) * reach S ρ * ρ))) := by
  have k0 : 0 < Fintype.card k := Fintype.card_pos
  have hS0 : 0 < S := by omega
  obtain ⟨η, act, h1, h2, h3⟩ := chain_has M hY hρ (by omega : Fintype.card k < S)
  have t0 := reach_pos hρ hS0
  refine ⟨act, h2, fun I h => ?_⟩
  set E : ℕ → ℝ := fun i => 3 * Fintype.card k * Y * S * √((2 ^ i : ℕ) * reach S ρ * ρ) with hE
  have E0 : ∀ i, 0 ≤ E i := fun i => by simp only [hE]; positivity
  have h4 := no_log (chain_bends hρ) (chain_beside (Y := Y)) (chain_asks (k := k) hY hρ (by omega)) hY h1 h2 h3 h (D₀ := sure (rays S ρ) (M.C h)⁻¹) (θ := 17 / 20) (E := E) (PricedEpisodes.doubt_nonneg (M.pos h).inv) E0 (by norm_num) (by norm_num) I (fun i _ => ?_) fun i _ => ?_
  · refine h4.trans (ENNReal.ofReal_le_ofReal ?_)
    have h5 : E I / (1 - 17 / 20) ^ 2 ≤ 45 * E I := by rw [div_le_iff₀ (by norm_num)]; nlinarith [E0 I]
    have h6 : E I * 45 = 135 * Fintype.card k * Y * S * √((2 ^ I : ℕ) * reach S ρ * ρ) := by simp only [hE]; ring
    have h7 : (0 : ℝ) ≤ 6 * (5 + 192 * S ^ 2) ^ 2 := by positivity
    refine (le_of_eq ?_).trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl (h5.trans (le_of_eq (by rw [← h6]; ring)))) h7)
    ring
  · have r : √((2 ^ i : ℕ) * reach S ρ * ρ) ≤ (17 / 20) ^ 2 * √((2 ^ (i + 1) : ℕ) * reach S ρ * ρ) := by
      rw [Real.sqrt_le_left (by positivity), mul_pow, Real.sq_sqrt (by positivity)]
      push_cast
      have : (0 : ℝ) ≤ 2 ^ i * reach S ρ * ρ := by positivity
      have e : ((17 / 20 : ℝ) ^ 2) ^ 2 * (2 ^ (i + 1) * reach S ρ * ρ) = 83521 / 80000 * (2 ^ i * reach S ρ * ρ) := by ring
      rw [e]; linarith
    have := mul_le_mul_of_nonneg_left r (by positivity : 0 ≤ 3 * Fintype.card k * Y * S)
    simp only [hE]; linarith
  · obtain ⟨n, hn⟩ : ∃ n, 2 ^ i = n + 1 := ⟨2 ^ i - 1, by have : 0 < 2 ^ i := by positivity
                                                          omega⟩
    refine ⟨probe M ρ (2 ^ i), fun n => probe_meas M n, ?_⟩
    simp only [hE]; rw [hn]; exact probe_loses M hY hρ hS0 hS n h
end Rate

end ByDone
end Bamdp

#print axioms Bamdp.ByDone.done_paid
#print axioms Bamdp.ByDone.done_gives
#print axioms Bamdp.ByDone.by_done
#print axioms Bamdp.ByDone.there_is
#print axioms Bamdp.ByDone.chain_asks
#print axioms Bamdp.ByDone.chain_done
#print axioms Bamdp.ByDone.no_log
#print axioms Bamdp.ByDone.chain_rate
