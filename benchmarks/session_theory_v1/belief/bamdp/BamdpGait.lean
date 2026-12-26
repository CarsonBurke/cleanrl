import BamdpNearBest

/-!
# An aim is a way of acting, not a held key

Moves known, with chance; pay linear: `φ (place, act) · v` in the mean, seen as `Y` or `- Y`; `|v| = 1` and not known. In `BamdpNearBest` an act holds its key. Here no key need be held, nor be met at all: a gait.

**What is paid.** `Swing`: a key is a part `α` in the ball and a swing, `β` here less `β` at the place come to, in the mean over the draws. A swing comes back, so in the long run only the mean of the `α` is paid (`comes_to`, `no_more`: 1 an act at most, but for `2 τ`). `Goes`: the way for aim `a` has over any `K` acts, from any place, a sum of keys within `T` of `K a`, in the mean over the draws. No place need be reached or held.

**The floor** (`floor`). `I`: any of the `m` circles of the prior (`d = 2 m` numbers). `s2`: how much of a key, squared, swings on them. `Λ`: what all acts lack in the mean over the prior, any agent, any record. Then
`Λ ≥ ∑_{j < N} (3/64) (#I Y)² / (2 Λ + (3/16) #I m Y² + s2 j)`.
An act tells of `v` by its whole key, and is paid for the part in the ball only. The part in the ball costs what it tells: that is the `2 Λ`. The swing tells for nothing: that is the `s2 j`. So
* `s2 = 0` on `I`: the root for ever, `0.11 #I Y √N` (`floor_root`; `floor_short` for `N ≤ (m Y)²`).
* else the root up to `√N = #I Y / s2` (`floor_until`; a stretch only for `s2 ≤ #I / m`, as the root starts at `√N = m Y`), and then only `(3/128) (#I Y)² / s2 · log N` (`floor_long`, `floor_log`).
With mean keys of length 1, keys of length `ℓ` and the lean across the mean, `s2 ≤ ℓ² - 1` (`across`). The root starts at `N = (m Y)²`, so for `ℓ² ≥ 2` there is no stretch of it left.
On the wheel the logarithm is the truth: `wheel_log`, where an agent that reads the swing loses at most `8 (m Y / s)² (1 + log N) + 8 m + s`, `s` the lean, and none less than `(3/128) (m Y / s)² log N`.

**One agent** (`seeks`): the way for each axis, `r = ⌈Z √N⌉` acts each, not stopping between, every pay written; then for good the way for what the sums point at. It loses at most `4 d Z √N + 2 d + (d + 1) T + 2 (d + 1) T² / Z²` (`seeks_most`). `Z² = Y² + J`, `J` the blur by chance in the moves: 0 without chance (`calm_sure`), at most `(Y + 2) T` with (`calm_any`).
* `ratio_gait`, `N ≥ (m Y)²`: the lead of ANY agent, told `v` or not, over `seeks` in any world is at most `(m / #I) (10 + 80 Z / Y + 80 τ / (Y √N) + 240 τ² / (Z² Y √N))` times the mean loss of any agent that isn't told.
* `ratio_short`, `N ≤ (m Y)²`: any one gait, `20.1 m / #I`.

**A wheel** (`wheel`): who stays is paid nothing (`wheel_still`), no key is its aim, a turn may slip. Leaning to one circle, `seeks` is within 282 of any agent (`wheel_ratio`). Leaning to all, `wheel_log`.

## Limits
* Both ratios need circles on which nothing swings. If the swing shows on all, on a body like the wheel, `seeks` is within a constant only up to about `√N = m Y / s2`; after that it loses about `√N / log N` times too much (by hand). One agent that is within a constant in both cases isn't given.
* `floor` is a floor: whether a swing can be read is up to the body. If `β` shows on all circles but any one body can't turn it to all, the truth is between.
* A swing that is linear, `β · v`, covers cycles and wheels. For a body where the best long-run pay from a place is known only as a convex function of `v`, `Swing` may fail (by hand).
* The agent is told `Y`, `N`, the moves, the keys and the ways. To find the ways is planning, and not here.
* `400 τ ≤ #I Y √N` (`400 τ ≤ (#I / m) N` when short): the life must be long beside the swing.
* Mean keys fill the unit ball. With corners the floor falls to about `log² N`; not worked on.

Not new in kind: that a two-sided bound for the ball is `d √N` is Rusmevichientong, Tsitsiklis 2010; that keys that vary on their own make a logarithm enough is known for bandits with contexts (Bastani, Bayati, Khosravi 2017; from memory, not looked up). That it is the swing of a gait that does so, and the trade `s2 j` against `2 Λ`, I haven't seen, but haven't searched.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace Gait
open Ladder LossyMemory HeldPlan NearBest
open Account hiding off

/-! ### The class -/

section Class
variable {G U X H k : Type*} [Fintype X] [Fintype k] {Q : Map G U X} {φ : G → U → k → ℝ} {Y : ℝ}

/-- No key pays more than `Y / 2`, whatever the direction. Keys may be longer than 1. -/
structure Small (φ : G → U → k → ℝ) (Y : ℝ) : Prop where
  pos : 0 < Y
  half : ∀ g u v, v ⬝ᵥ v ≤ 1 → |φ g u ⬝ᵥ v| ≤ Y / 2

lemma Small.one (K : Small φ Y) {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) (g u) : |φ g u ⬝ᵥ v / Y| ≤ 1 / 2 := by
  rw [abs_div, abs_of_pos K.pos, div_le_iff₀ K.pos]; linarith [K.half g u v hv]

/-- **A life.** The act moves the body, by known moves with chance, and the key `φ (place, act)` pays `φ · v` in the mean, seen as `Y` or `- Y`. The record is any that keeps the place. -/
noncomputable def life (Q : Map G U X) (K : Small φ Y) {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) (b : H → G) (nx : H → U → X × Bool → H) : Life H U (X × Bool) where
  p h u o := Q.c (b h) u o.1 * ((1 + (if o.2 then 1 else -1) * (φ (b h) u ⬝ᵥ v / Y)) / 2)
  next := nx
  pay _ _ o := if o.2 then Y else -Y
  nn h u o := by
    have := abs_le.1 (K.one hv (b h) u)
    refine mul_nonneg (Q.nn _ _ _) ?_
    split_ifs <;> linarith
  one h u := by
    rw [Fintype.sum_prod_type]
    refine Eq.trans (sum_congr rfl fun x _ => ?_) (Q.one (b h) u)
    rw [Fintype.sum_bool]; simp only [ite_true, Bool.false_eq_true, ite_false]; ring

variable (K : Small φ Y) {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) {b : H → G} {nx : H → U → X × Bool → H}

lemma mean_two (h : H) (u : U) (F : X × Bool → ℝ) : ∑ o, (life Q K hv b nx).p h u o * F o =
    ∑ x, Q.c (b h) u x * ((1 + φ (b h) u ⬝ᵥ v / Y) / 2 * F (x, true) + (1 - φ (b h) u ⬝ᵥ v / Y) / 2 * F (x, false)) := by
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun x _ => ?_
  simp [life]; ring

lemma mean_place (h : H) (u : U) (F : X → ℝ) : ∑ o, (life Q K hv b nx).p h u o * F o.1 = ∑ x, Q.c (b h) u x * F x := by
  rw [mean_two]; exact sum_congr rfl fun x _ => by ring

lemma mean_pay (h : H) (u : U) : ∑ o, (life Q K hv b nx).p h u o * (if o.2 then Y else -Y) = φ (b h) u ⬝ᵥ v := by
  have hY := K.pos
  rw [mean_two]; simp only [ite_true, Bool.false_eq_true, ite_false]
  rw [← sum_mul, Q.one]; field_simp; ring

/-- **What a key is made of**: a part `α` in the ball, and a swing that comes back, `β` at the place left less `β` at the place come to, in the mean over the draws. So over a long run no way is paid more than 1 an act, and what a way is paid is `v` times the mean of its `α`. -/
structure Swing (Q : Map G U X) (φ α : G → U → k → ℝ) (β : G → k → ℝ) (τ : ℝ) : Prop where
  ball : ∀ g u, α g u ⬝ᵥ α g u ≤ 1
  key : ∀ g u w, φ g u ⬝ᵥ w = α g u ⬝ᵥ w + (β g ⬝ᵥ w - ∑ x, Q.c g u x * (β (Q.go g u x) ⬝ᵥ w))
  near : ∀ g w, w ⬝ᵥ w ≤ 1 → |β g ⬝ᵥ w| ≤ τ

variable {α : G → U → k → ℝ} {β : G → k → ℝ} {τ : ℝ}

/-- What an act lacks. -/
def lack (α : G → U → k → ℝ) (b : H → G) (v : k → ℝ) (h : H) (u : U) : ℝ := 1 - α (b h) u ⬝ᵥ v

lemma lack_sq (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (hv1 : v ⬝ᵥ v = 1) (h : H) (u) : (α (b h) u - v) ⬝ᵥ (α (b h) u - v) ≤ 2 * lack α b v h u := by
  simp only [lack, sub_dotProduct, dotProduct_sub, dotProduct_comm v]; linarith [hα (b h) u]

/-- **What any agent earns** is 1 an act less what its acts lack, but for `2 τ`. -/
theorem comes_to (B : Swing Q φ α β τ) (hb : ∀ h u o, b (nx h u o) = Q.go (b h) u o.1) (σ : ℕ → H → U) : ∀ (n : ℕ) h,
    |earn (life Q K hv b nx) σ n h + toll (life Q K hv b nx) σ (fun n h => lack α b v h (σ n h)) n h - n - β (b h) ⬝ᵥ v| ≤ τ
  | 0, h => by simp only [earn, toll, Nat.cast_zero]; rw [add_zero, sub_zero, zero_sub, abs_neg]; exact B.near _ _ hv
  | n + 1, h => by
    set L := life Q K hv b nx with hL
    set u := σ n h
    have p0 : ∀ o, 0 ≤ L.p h u o := L.nn h u
    have hm := mean_pay (Q := Q) (b := b) (nx := nx) K hv h u
    have hβ := mean_place (Q := Q) (b := b) (nx := nx) K hv h u fun x => β (Q.go (b h) u x) ⬝ᵥ v
    have hk := B.key (b h) u v
    set F := fun o => earn L σ n (nx h u o) + toll L σ (fun n h => lack α b v h (σ n h)) n (nx h u o) - n - β (b (nx h u o)) ⬝ᵥ v with hF
    have e : earn L σ (n + 1) h + toll L σ (fun n h => lack α b v h (σ n h)) (n + 1) h - (n + 1 : ℕ) - β (b h) ⬝ᵥ v = ∑ o, L.p h u o * F o := by
      have e1 : ∀ o, L.p h u o * F o = L.p h u o * earn L σ n (nx h u o) + L.p h u o * toll L σ (fun n h => lack α b v h (σ n h)) n (nx h u o) - L.p h u o * n - L.p h u o * (β (Q.go (b h) u o.1) ⬝ᵥ v) := fun o => by
        simp only [hF, hb]; ring
      simp only [e1, sum_sub_distrib, sum_add_distrib]
      rw [hβ, ← sum_mul, L.one, earn, toll]
      change ∑ o, L.p h u o * ((if o.2 then Y else -Y) + earn L σ n (nx h u o)) + (lack α b v h u + ∑ o, L.p h u o * toll L σ _ n (nx h u o)) - _ - _ = _
      simp only [mul_add, sum_add_distrib]
      rw [hm, hk, lack]; push_cast; ring
    rw [e]
    calc _ ≤ ∑ o, |L.p h u o * F o| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ o, L.p h u o * τ := sum_le_sum fun o _ => by rw [abs_mul, abs_of_nonneg (p0 o)]; exact mul_le_mul_of_nonneg_left (comes_to B hb σ n (nx h u o)) (p0 o)
      _ = τ := by rw [← sum_mul, L.one, one_mul]

include K hv in
/-- **No agent earns more**, told `v` or not. -/
theorem no_more (B : Swing Q φ α β τ) (hv1 : v ⬝ᵥ v = 1) (hb : ∀ h u o, b (nx h u o) = Q.go (b h) u o.1) (σ : ℕ → H → U) (n : ℕ) (h) : earn (life Q K hv b nx) σ n h ≤ n + 2 * τ := by
  have h1 := (abs_le.1 (comes_to K hv B hb σ n h)).2
  have h2 := (abs_le.1 (B.near (b h) v hv)).2
  have h3 : ∀ (n : ℕ) h, 0 ≤ toll (life Q K hv b nx) σ (fun n h => lack α b v h (σ n h)) n h := fun n => by
    induction n with
    | zero => exact fun _ => le_rfl
    | succ n ih => exact fun h => add_nonneg (by have := lack_sq (b := b) B.ball hv1 h (σ n h); linarith [dot_nonneg (α (b h) (σ n h) - v)]) (sum_nonneg fun o _ => mul_nonneg ((life Q K hv b nx).nn _ _ _) (ih _))
  linarith [h3 n h]
end Class

/-! ### One act, two worlds -/

section One
variable {H A O : Type*} [Fintype O]

lemma toll_nn {L : Life H A O} {σ : ℕ → H → A} {e : ℕ → H → ℝ} (he : ∀ n h, 0 ≤ e n h) : ∀ n h, 0 ≤ toll L σ e n h
  | 0, _ => le_rfl
  | n + 1, h => add_nonneg (he n h) (sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (toll_nn he n _))

lemma toll_mono {L : Life H A O} {σ : ℕ → H → A} {e e' : ℕ → H → ℝ} (he : ∀ n h, e n h ≤ e' n h) : ∀ n h, toll L σ e n h ≤ toll L σ e' n h
  | 0, _ => le_rfl
  | n + 1, h => add_le_add (he n h) (sum_le_sum fun _ _ => mul_le_mul_of_nonneg_left (toll_mono he n _) (L.nn _ _ _))

/-- Only the act with `r` to come. -/
noncomputable def only (r : ℕ) (e : ℕ → H → ℝ) (n : ℕ) (h : H) : ℝ := if n = r then e n h else 0
/-- Only the acts before it. -/
noncomputable def ere (r : ℕ) (e : ℕ → H → ℝ) (n : ℕ) (h : H) : ℝ := if r < n then e n h else 0

lemma only_nn {r} {e : ℕ → H → ℝ} (he : ∀ n h, 0 ≤ e n h) (n h) : 0 ≤ only r e n h := by unfold only; split_ifs <;> simp [he]
lemma ere_nn {r} {e : ℕ → H → ℝ} (he : ∀ n h, 0 ≤ e n h) (n h) : 0 ≤ ere r e n h := by unfold ere; split_ifs <;> simp [he]

lemma toll_ere (L : Life H A O) (σ : ℕ → H → A) (r : ℕ) (c : ℝ) : ∀ n h, toll L σ (ere r fun _ _ => c) n h = (n - (r + 1) : ℕ) * c
  | 0, _ => by simp [toll]
  | n + 1, h => by
    rw [toll]; simp only [toll_ere L σ r c n, one_mean]
    unfold ere; split_ifs with h1
    · rw [show n + 1 - (r + 1) = n - (r + 1) + 1 by omega]; push_cast; ring
    · rw [show n + 1 - (r + 1) = 0 by omega, show n - (r + 1) = 0 by omega]; simp

/-- **One agent, two worlds, one act.** If no act is good in both, the act with `r` to come lacks something in one, but for what the acts before it told of which it is. -/
theorem pair_one {L L' : Life H A O} {σ : ℕ → H → A} (hn : L'.next = L.next) {e e' i i' : H → A → ℝ} {D : ℝ} (hD : 0 ≤ D) (he : ∀ h a, 0 ≤ e h a) (he' : ∀ h a, 0 ≤ e' h a) (hi : ∀ h a, 0 ≤ i h a) (hi' : ∀ h a, 0 ≤ i' h a)
    (far : ∀ h a p q, 0 ≤ p → 0 ≤ q → D * har p q ≤ p * e h a + q * e' h a)
    (tells : ∀ h a p q, 0 ≤ p → 0 ≤ q → har p q - (p * i h a + q * i' h a) ≤ ∑ o, har (p * L.p h a o) (q * L'.p h a o)) (r : ℕ) :
    ∀ n h p q, 0 ≤ p → 0 ≤ q → D * har p q ≤ p * toll L σ (only r fun n h => e h (σ n h)) (r + 1 + n) h + q * toll L' σ (only r fun n h => e' h (σ n h)) (r + 1 + n) h +
      D * (p * toll L σ (ere r fun n h => i h (σ n h)) (r + 1 + n) h + q * toll L' σ (ere r fun n h => i' h (σ n h)) (r + 1 + n) h)
  | 0, h, p, q, hp, hq => by
    have a1 : ∀ {L : Life H A O} {e : H → A → ℝ}, (∀ h a, 0 ≤ e h a) → e h (σ r h) ≤ toll L σ (only r fun n h => e h (σ n h)) (r + 1 + 0) h := fun {L e} he => by
      rw [add_zero, toll]
      have : only r (fun n h => e h (σ n h)) r h = e h (σ r h) := ite_eq_left rfl
      rw [this]
      exact le_add_of_nonneg_right (sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (toll_nn (only_nn fun _ _ => he _ _) _ _))
    have a2 : ∀ {L : Life H A O} {e : H → A → ℝ}, (∀ h a, 0 ≤ e h a) → 0 ≤ toll L σ (ere r fun n h => e h (σ n h)) (r + 1 + 0) h := fun he => toll_nn (ere_nn fun _ _ => he _ _) _ _
    have := far h (σ r h) p q hp hq
    have := mul_le_mul_of_nonneg_left (a1 (L := L) he) hp
    have := mul_le_mul_of_nonneg_left (a1 (L := L') he') hq
    have := mul_nonneg hD (add_nonneg (mul_nonneg hp (a2 (L := L) hi)) (mul_nonneg hq (a2 (L := L') hi')))
    linarith
  | n + 1, h, p, q, hp, hq => by
    set a := σ (r + 1 + n) h
    have h1 := sum_le_sum fun o (_ : o ∈ univ) => pair_one hn hD he he' hi hi' far tells r n (L.next h a o) (p * L.p h a o) (q * L'.p h a o) (σ := σ) (mul_nonneg hp (L.nn _ _ _)) (mul_nonneg hq (L'.nn _ _ _))
    rw [← mul_sum] at h1
    have h2 := mul_le_mul_of_nonneg_left (tells h a p q hp hq) hD
    have o1 : ∀ e : ℕ → H → ℝ, only r e (r + 1 + n) h = 0 := fun e => ite_eq_right (by omega)
    have o2 : ∀ e : ℕ → H → ℝ, ere r e (r + 1 + n) h = e (r + 1 + n) h := fun e => ite_eq_left (by omega)
    rw [show r + 1 + (n + 1) = r + 1 + n + 1 by ring]
    simp only [toll, o1, o2, zero_add, hn]
    simp only [sum_add_distrib, mul_assoc, ← mul_sum] at h1
    change D * (har p q - (p * i h a + q * i' h a)) ≤ _ at h2
    change _ ≤ p * _ + q * _ + D * (p * (i h a + _) + q * (i' h a + _))
    linarith

lemma har_le {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) : har p q ≤ (p + q) / 4 := by
  rcases (add_nonneg hp hq).eq_or_lt with h | h
  · rw [har, ← h]; simp
  · rw [har, div_le_iff₀ h]; nlinarith [sq_nonneg (p - q)]

/-- Act by act is all. -/
lemma toll_acts (L : Life H A O) (σ : ℕ → H → A) (e : ℕ → H → ℝ) (N : ℕ) (h) : ∑ r ∈ range N, toll L σ (only r e) N h = toll L σ e N h := by
  rw [← toll_sum L σ (range N) (fun r => only r e) N h]
  have : ∀ n ≤ N, ∀ h, toll L σ (fun n h => ∑ i ∈ range N, only i e n h) n h = toll L σ e n h := fun n => by
    induction n with
    | zero => exact fun _ _ => rfl
    | succ n ih =>
      intro hn h
      rw [toll, toll]; congr 1
      · unfold only; rw [sum_ite_eq]; exact ite_eq_left (mem_range.2 hn)
      · exact sum_congr rfl fun o _ => by rw [ih (by omega)]
  exact this N le_rfl h
end One

/-! ### The floor -/

section Floor
open MeasureTheory Complex
variable {G U X H : Type*} [Fintype X] {m : ℕ} {Q : Map G U X} {φ α : G → U → Fin m × Bool → ℝ} {β : G → Fin m × Bool → ℝ} {Y τ s2 D : ℝ} {b : H → G} {nx : H → U → X × Bool → H}

/-- What of `z` lies on one circle, squared. -/
def on (z : Fin m × Bool → ℝ) (i : Fin m) : ℝ := z (i, true) ^ 2 + z (i, false) ^ 2

lemma on_nn (z : Fin m × Bool → ℝ) (i) : 0 ≤ on z i := by unfold on; positivity

/-- What turning one circle does to a pay. -/
lemma turn_sq (z : Fin m × Bool → ℝ) (t : Fin m → Circle) (i : Fin m) (u : Circle) : (z ⬝ᵥ dir t - z ⬝ᵥ dir (turnBy i u * t)) ^ 2 ≤ (‖(u : ℂ) - 1‖ / √m) ^ 2 * on z i := by
  set t' := turnBy i u * t
  have h0 : off (dir t') t' i = 0 := by simp [off]
  have h1 : off (dir t') t i ≤ (‖(u : ℂ) - 1‖ / √m) ^ 2 := by
    have h := turn_near (dir t') t i u
    rw [show off (dir t') (turnBy i u * t) i = 0 from h0, Real.sqrt_zero, zero_sub, abs_neg, abs_of_nonneg (Real.sqrt_nonneg _)] at h
    rw [← Real.sq_sqrt (off_nonneg (dir t') t i)]
    exact pow_le_pow_left₀ (Real.sqrt_nonneg _) h 2
  have h2 : z ⬝ᵥ dir t - z ⬝ᵥ dir t' = z (i, true) * (dir t (i, true) - dir t' (i, true)) + z (i, false) * (dir t (i, false) - dir t' (i, false)) := by
    rw [← dotProduct_sub, dotProduct, Fintype.sum_prod_type, sum_eq_single i (fun j _ hj => by simp [t', dir, turn_same i j hj]) (by simp), Fintype.sum_bool]
    simp only [Pi.sub_apply]
  rw [h2]
  refine le_trans ?_ (mul_le_mul_of_nonneg_right h1 (on_nn z i))
  simp only [off, on]
  nlinarith [sq_nonneg (z (i, true) * (dir t (i, false) - dir t' (i, false)) - z (i, false) * (dir t (i, true) - dir t' (i, true)))]

variable (hm : 0 < m) (K : Small φ Y)

/-- The life in the world at `t`. -/
noncomputable def lifeAt (Q : Map G U X) (b : H → G) (nx : H → U → X × Bool → H) (t : Fin m → Circle) : Life H U (X × Bool) := life Q K (dir_sq hm t).le b nx

lemma dot_cont (z : Fin m × Bool → ℝ) : Continuous fun t : Fin m → Circle => z ⬝ᵥ dir t := continuous_finsetSum _ fun i _ => continuous_const.mul (dir_cont i)

lemma p_cont (h : H) (u : U) (o : X × Bool) : Continuous fun t => (lifeAt hm K Q b nx t).p h u o := by
  have h1 := dot_cont (φ (b h) u)
  simp only [lifeAt, life]; fun_prop

lemma earn_cont (σ : ℕ → H → U) : ∀ n h, Continuous fun t => earn (lifeAt hm K Q b nx t) σ n h
  | 0, _ => continuous_const
  | n + 1, _ => continuous_finsetSum _ fun o _ => (p_cont hm K _ _ o).mul (continuous_const.add (earn_cont σ n _))

lemma toll_cont (σ : ℕ → H → U) {e : (Fin m → Circle) → ℕ → H → ℝ} (he : ∀ n h, Continuous fun t => e t n h) : ∀ n h, Continuous fun t => toll (lifeAt hm K Q b nx t) σ (e t) n h
  | 0, _ => continuous_const
  | n + 1, h => (he n h).add (continuous_finsetSum _ fun o _ => (p_cont hm K _ _ o).mul (toll_cont σ he n _))

/-- What an act tells of one circle: for its part in the ball it is paid for, for its swing it isn't. -/
noncomputable def shows (φ α : G → U → Fin m × Bool → ℝ) (b : H → G) (Y D : ℝ) (t : Fin m → Circle) (i : Fin m) (h : H) (u : U) : ℝ := D / (6 * Y ^ 2) * (off (α (b h) u) t i + on (φ (b h) u - α (b h) u) i)

lemma shows_nn (hD : 0 ≤ D) (t : Fin m → Circle) (i) (h : H) (u : U) : 0 ≤ shows φ α b Y D t i h u := mul_nonneg (by positivity) (add_nonneg (off_nonneg _ _ _) (on_nn _ _))

/-- One circle, two worlds, the act with `r` to come. -/
lemma circle_one (hD0 : 0 < D) (hDm : D * m ≤ 4) (σ : ℕ → H → U) (r n : ℕ) (h₀ : H) (i : Fin m) :
    D / 2 ≤ 2 * ∫ t, toll (lifeAt hm K Q b nx t) σ (only r fun n h => off (α (b h) (σ n h)) t i) (r + 1 + n) h₀ ∂even m +
      D * (2 * ∫ t, toll (lifeAt hm K Q b nx t) σ (ere r fun n h => shows φ α b Y D t i h (σ n h)) (r + 1 + n) h₀ ∂even m) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hY := K.pos
  obtain ⟨u, hu⟩ := point (mul_nonneg hD0.le hm'.le) hDm
  have hu' : (‖(u : ℂ) - 1‖ / √m) ^ 2 = D := by rw [div_pow, hu, Real.sq_sqrt hm'.le]; field_simp
  set A := fun t => toll (lifeAt hm K Q b nx t) σ (only r fun n h => off (α (b h) (σ n h)) t i) (r + 1 + n) h₀ with hA
  set B := fun t => toll (lifeAt hm K Q b nx t) σ (ere r fun n h => shows φ α b Y D t i h (σ n h)) (r + 1 + n) h₀ with hB
  have key : ∀ t, D / 2 ≤ (A t + A (turnBy i u * t)) + D * (B t + B (turnBy i u * t)) := fun t => by
    set t' := turnBy i u * t with ht'
    have both : ∀ (a : Fin m × Bool → ℝ) p q, 0 ≤ p → 0 ≤ q → har p q * (√(off a t i) + √(off a t' i)) ^ 2 ≤ p * off a t i + q * off a t' i := fun a p q hp hq => by
      have := har_sq hp hq (x := √(off a t i)) (y := √(off a t' i))
      rwa [Real.sq_sqrt (off_nonneg _ _ _), Real.sq_sqrt (off_nonneg _ _ _)] at this
    have h1 := pair_one (L := lifeAt hm K Q b nx t) (L' := lifeAt hm K Q b nx t') (σ := σ) rfl (e := fun h a => off (α (b h) a) t i) (e' := fun h a => off (α (b h) a) t' i)
      (i := fun h a => shows φ α b Y D t i h a) (i' := fun h a => shows φ α b Y D t' i h a) (D := D) hD0.le
      (fun _ _ => off_nonneg _ _ _) (fun _ _ => off_nonneg _ _ _) (shows_nn hD0.le t i) (shows_nn hD0.le t' i)
      (fun h a p q hp hq => by
        refine le_trans ?_ (both _ p q hp hq)
        rw [mul_comm]
        exact mul_le_mul_of_nonneg_left (by rw [← hu']; exact pow_le_pow_left₀ (by positivity) (turn_far _ _ _ _) 2) (har_nonneg hp hq))
      (fun h a p q hp hq => by
        set x := φ (b h) a
        set y := α (b h) a
        set s := x ⬝ᵥ dir t / Y with hs
        set s' := x ⬝ᵥ dir t' / Y with hs'
        have e1 : ∑ o, har (p * (lifeAt hm K Q b nx t).p h a o) (q * (lifeAt hm K Q b nx t').p h a o) = har (p * ((1 + s) / 2)) (q * ((1 + s') / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - s') / 2)) := by
          rw [Fintype.sum_prod_type]
          refine Eq.trans (b := ∑ z, Q.c (b h) a z * (har (p * ((1 + s) / 2)) (q * ((1 + s') / 2)) + har (p * ((1 - s) / 2)) (q * ((1 - s') / 2)))) (sum_congr rfl fun z _ => ?_) (by rw [← sum_mul, Q.one, one_mul])
          rw [Fintype.sum_bool, mul_add, ← har_mul, ← har_mul]
          simp only [lifeAt, life, ite_true, Bool.false_eq_true, ite_false]
          congr 2 <;> ring
        rw [e1]
        refine le_trans ?_ (har_step hp hq (K.one (dir_sq hm t).le (b h) a) (K.one (dir_sq hm t').le (b h) a))
        have g0 := har_nonneg hp hq
        -- the part in the ball
        have g1 : (y ⬝ᵥ dir t - y ⬝ᵥ dir t') ^ 2 ≤ D * (√(off y t i) + √(off y t' i)) ^ 2 / 4 := by
          have h5 : y ⬝ᵥ dir t - y ⬝ᵥ dir t' = (√(off y t' i) - √(off y t i)) * (√(off y t i) + √(off y t' i)) / 2 := by
            rw [turn_dot hm y t i u]
            have e2 := Real.sq_sqrt (off_nonneg y t i)
            have e3 := Real.sq_sqrt (off_nonneg y t' i)
            linarith
          have near : (√(off y t' i) - √(off y t i)) ^ 2 ≤ D := by
            rw [← hu']; exact sq_le_sq' (by linarith [(abs_le.1 (turn_near y t i u)).1]) (abs_le.1 (turn_near y t i u)).2
          rw [h5, div_pow, mul_pow]
          have := mul_le_mul_of_nonneg_right near (sq_nonneg (√(off y t i) + √(off y t' i)))
          linarith
        -- the swing
        have g2 : ((x - y) ⬝ᵥ dir t - (x - y) ⬝ᵥ dir t') ^ 2 ≤ D * on (x - y) i := by have := turn_sq (x - y) t i u; rwa [hu'] at this
        have g3 : (s - s') ^ 2 ≤ (D * (√(off y t i) + √(off y t' i)) ^ 2 / 2 + 2 * (D * on (x - y) i)) / Y ^ 2 := by
          have e2 : s - s' = ((y ⬝ᵥ dir t - y ⬝ᵥ dir t') + ((x - y) ⬝ᵥ dir t - (x - y) ⬝ᵥ dir t')) / Y := by rw [hs, hs', sub_dotProduct, sub_dotProduct]; ring
          rw [e2, div_pow]
          refine div_le_div_of_nonneg_right ?_ (sq_nonneg _)
          nlinarith [sq_nonneg ((y ⬝ᵥ dir t - y ⬝ᵥ dir t') - ((x - y) ⬝ᵥ dir t - (x - y) ⬝ᵥ dir t'))]
        have g4 := mul_le_mul_of_nonneg_left g3 g0
        have g5 := mul_le_mul_of_nonneg_left (both y p q hp hq) (by positivity : 0 ≤ D / (6 * Y ^ 2))
        have g6 := mul_le_mul_of_nonneg_left (har_le hp hq) (mul_nonneg (by positivity : 0 ≤ 2 * D / (3 * Y ^ 2)) (on_nn (x - y) i))
        have e4 : har p q * ((D * (√(off y t i) + √(off y t' i)) ^ 2 / 2 + 2 * (D * on (x - y) i)) / Y ^ 2) = 3 * (D / (6 * Y ^ 2) * (har p q * (√(off y t i) + √(off y t' i)) ^ 2)) + 3 * (2 * D / (3 * Y ^ 2) * on (x - y) i * har p q) := by field_simp; ring
        have e5 : 2 * D / (3 * Y ^ 2) * on (x - y) i * ((p + q) / 4) = D / (6 * Y ^ 2) * (p * on (x - y) i + q * on (x - y) i) := by field_simp; ring
        rw [e4] at g4; rw [e5] at g6
        simp only [shows]
        change har p q - (p * (D / (6 * Y ^ 2) * (off y t i + on (x - y) i)) + q * (D / (6 * Y ^ 2) * (off y t' i + on (x - y) i))) ≤ _
        linarith) r n h₀ 1 1 zero_le_one zero_le_one
    simp only [har] at h1
    change _ ≤ 1 * A t + 1 * A t' + D * (1 * B t + 1 * B t') at h1
    linarith
  have oc : ∀ (x : Fin m × Bool → ℝ), Continuous fun t : Fin m → Circle => off x t i := fun x => by
    unfold off; exact ((continuous_const.sub (dir_cont _)).pow 2).add ((continuous_const.sub (dir_cont _)).pow 2)
  have c : Continuous A := toll_cont hm K σ (e := fun t => only r fun n h => off (α (b h) (σ n h)) t i) (fun n h => by unfold only; split_ifs; exacts [oc _, continuous_const]) _ h₀
  have d : Continuous B := toll_cont hm K σ (e := fun t => ere r fun n h => shows φ α b Y D t i h (σ n h)) (fun n h => by unfold ere; split_ifs; exacts [continuous_const.mul ((oc _).add continuous_const), continuous_const]) _ h₀
  have tc : Continuous fun t => turnBy i u * t := continuous_const.mul continuous_id
  have iA := fine c
  have iB := fine d
  have iA' : Integrable (fun t => A (turnBy i u * t)) (even m) := fine (c.comp tc)
  have iB' : Integrable (fun t => B (turnBy i u * t)) (even m) := fine (d.comp tc)
  have h1 : ∫ _, D / 2 ∂even m ≤ ∫ t, ((A t + A (turnBy i u * t)) + D * (B t + B (turnBy i u * t))) ∂even m :=
    integral_mono (integrable_const _) ((iA.add iA').add ((iB.add iB').const_mul D)) key
  rw [integral_add (f := fun t => A t + A (turnBy i u * t)) (g := fun t => D * (B t + B (turnBy i u * t))) (iA.add iA') ((iB.add iB').const_mul D), integral_const_mul, integral_add iA iA', integral_add iB iB',
    integral_mul_left_eq_self A (turnBy i u), integral_mul_left_eq_self B (turnBy i u)] at h1
  simp only [integral_const, probReal_univ, one_smul] at h1
  linarith

/-- What the acts of a life lack, in the mean over the prior. -/
noncomputable def lacked (Q : Map G U X) (α : G → U → Fin m × Bool → ℝ) (b : H → G) (nx : H → U → X × Bool → H) (σ : ℕ → H → U) (N : ℕ) (h₀ : H) : ℝ :=
  ∫ t, toll (lifeAt hm K Q b nx t) σ (fun n h => lack α b (dir t) h (σ n h)) N h₀ ∂even m

include hm in
lemma lack_nn (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (t : Fin m → Circle) (h : H) (u) : 0 ≤ lack α b (dir t) h u := by
  have := lack_sq (b := b) hα (dir_sq hm t) h u; linarith [dot_nonneg (α (b h) u - dir t)]

lemma lack_cont (h : H) (u : U) : Continuous fun t : Fin m → Circle => lack α b (dir t) h u := continuous_const.sub (dot_cont _)

lemma lacked_nn (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (σ : ℕ → H → U) (N h₀) : 0 ≤ lacked hm K Q α b nx σ N h₀ :=
  integral_nonneg fun t => toll_nn (fun _ _ => lack_nn hm hα t _ _) _ _

/-- **One act.** `I`: any of the circles, `s2`: how much, squared, the swing of a key shows on them. -/
lemma act_floor (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (I : Finset (Fin m)) (hs : ∀ g u, ∑ i ∈ I, on (φ g u - α g u) i ≤ s2) (hD0 : 0 < D) (hDm : D * m ≤ 4) (σ : ℕ → H → U) (r n : ℕ) (h₀ : H) :
    #I * D / 8 - D ^ 2 / (12 * Y ^ 2) * (2 * lacked hm K Q α b nx σ (r + 1 + n) h₀ + s2 * n) ≤ ∫ t, toll (lifeAt hm K Q b nx t) σ (only r fun n h => lack α b (dir t) h (σ n h)) (r + 1 + n) h₀ ∂even m := by
  have hY := K.pos
  have h1 := sum_le_sum fun i (_ : i ∈ I) => circle_one (α := α) (Q := Q) (b := b) (nx := nx) hm K hD0 hDm σ r n h₀ i
  have oc : ∀ (x : Fin m × Bool → ℝ) i, Continuous fun t : Fin m → Circle => off x t i := fun x i => by
    unfold off; exact ((continuous_const.sub (dir_cont _)).pow 2).add ((continuous_const.sub (dir_cont _)).pow 2)
  have c1 : ∀ i, Continuous fun t => toll (lifeAt hm K Q b nx t) σ (only r fun n h => off (α (b h) (σ n h)) t i) (r + 1 + n) h₀ := fun i =>
    toll_cont hm K σ (e := fun t => only r fun n h => off (α (b h) (σ n h)) t i) (fun n h => by unfold only; split_ifs; exacts [oc _ _, continuous_const]) _ h₀
  have c2 : ∀ i, Continuous fun t => toll (lifeAt hm K Q b nx t) σ (ere r fun n h => shows φ α b Y D t i h (σ n h)) (r + 1 + n) h₀ := fun i =>
    toll_cont hm K σ (e := fun t => ere r fun n h => shows φ α b Y D t i h (σ n h)) (fun n h => by unfold ere; split_ifs; exacts [continuous_const.mul ((oc _ _).add continuous_const), continuous_const]) _ h₀
  have c3 : Continuous fun t => toll (lifeAt hm K Q b nx t) σ (only r fun n h => lack α b (dir t) h (σ n h)) (r + 1 + n) h₀ :=
    toll_cont hm K σ (e := fun t => only r fun n h => lack α b (dir t) h (σ n h)) (fun n h => by unfold only; split_ifs; exacts [lack_cont _ _, continuous_const]) _ h₀
  have c4 : Continuous fun t => toll (lifeAt hm K Q b nx t) σ (fun n h => lack α b (dir t) h (σ n h)) (r + 1 + n) h₀ := toll_cont hm K σ (e := fun t n h => lack α b (dir t) h (σ n h)) (fun n h => lack_cont _ _) _ h₀
  have some : ∀ t (x : Fin m × Bool → ℝ), ∑ i ∈ I, off x t i ≤ (x - dir t) ⬝ᵥ (x - dir t) := fun t x => by
    rw [off_sum]; exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => off_nonneg _ _ _
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, ← integral_finsetSum _ fun i _ => fine (c1 i), ← integral_finsetSum _ fun i _ => fine (c2 i)] at h1
  have h2 : ∫ t, ∑ i ∈ I, toll (lifeAt hm K Q b nx t) σ (only r fun n h => off (α (b h) (σ n h)) t i) (r + 1 + n) h₀ ∂even m ≤ ∫ t, 2 * toll (lifeAt hm K Q b nx t) σ (only r fun n h => lack α b (dir t) h (σ n h)) (r + 1 + n) h₀ ∂even m := by
    refine integral_mono (fine (continuous_finsetSum _ fun i _ => c1 i)) (fine (continuous_const.mul c3)) fun t => ?_
    simp only
    rw [← toll_sum, ← toll_mul]
    refine toll_mono (fun n h => ?_) _ _
    unfold only
    split_ifs
    · exact (some t _).trans (lack_sq hα (dir_sq hm t) h _)
    · simp
  have h3 : ∫ t, ∑ i ∈ I, toll (lifeAt hm K Q b nx t) σ (ere r fun n h => shows φ α b Y D t i h (σ n h)) (r + 1 + n) h₀ ∂even m ≤
      ∫ t, D / (6 * Y ^ 2) * (2 * toll (lifeAt hm K Q b nx t) σ (fun n h => lack α b (dir t) h (σ n h)) (r + 1 + n) h₀ + n * s2) ∂even m := by
    refine integral_mono (fine (continuous_finsetSum _ fun i _ => c2 i)) (fine (continuous_const.mul ((continuous_const.mul c4).add continuous_const))) fun t => ?_
    simp only
    have e := toll_ere (lifeAt hm K Q b nx t) σ r s2 (r + 1 + n) h₀
    rw [show r + 1 + n - (r + 1) = n by omega] at e
    rw [← e, ← toll_sum, ← toll_mul, ← toll_add, ← toll_mul]
    refine toll_mono (fun n h => ?_) _ _
    unfold ere
    have l0 := lack_nn (b := b) hm hα t h (σ n h)
    split_ifs
    · simp only [shows]
      rw [← mul_sum, sum_add_distrib]
      exact mul_le_mul_of_nonneg_left (add_le_add ((some t _).trans (lack_sq hα (dir_sq hm t) h _)) (hs _ _)) (by positivity)
    · simp only [sum_const_zero]; positivity
  rw [integral_const_mul] at h2
  rw [integral_const_mul, integral_add (f := fun t => 2 * toll (lifeAt hm K Q b nx t) σ (fun n h => lack α b (dir t) h (σ n h)) (r + 1 + n) h₀) (fine (continuous_const.mul c4)) (integrable_const _), integral_const_mul] at h3
  simp only [integral_const, probReal_univ, one_smul] at h3
  change _ ≤ D / (6 * Y ^ 2) * (2 * lacked hm K Q α b nx σ (r + 1 + n) h₀ + n * s2) at h3
  set J := ∫ t, ∑ i ∈ I, toll (lifeAt hm K Q b nx t) σ (ere r fun n h => shows φ α b Y D t i h (σ n h)) (r + 1 + n) h₀ ∂even m
  have h4 := mul_le_mul_of_nonneg_left h3 hD0.le
  rw [sum_const, nsmul_eq_mul] at h1
  have e : D * (D / (6 * Y ^ 2) * (2 * lacked hm K Q α b nx σ (r + 1 + n) h₀ + n * s2)) = 2 * (D ^ 2 / (12 * Y ^ 2) * (2 * lacked hm K Q α b nx σ (r + 1 + n) h₀ + s2 * n)) := by field_simp; ring
  rw [e] at h4
  linarith

/-- **The floor for keys that swing.** `I`: any `#I` of the `m` circles, `s2`: how much, squared, the swing of a key shows on them, not being paid for. `Λ`, what all acts lack in the mean over the prior, is at least `∑ A / (2 Λ + 4 A' + s2 j)` over the acts, `A = 3/64 (#I Y)²`. For every length of life. -/
theorem floor (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (I : Finset (Fin m)) (hI : 0 < #I) (hs : ∀ g u, ∑ i ∈ I, on (φ g u - α g u) i ≤ s2) (h2 : 0 ≤ s2) (σ : ℕ → H → U) (N : ℕ) (h₀ : H) :
    ∑ j ∈ range N, 3 / 64 * (#I * Y) ^ 2 / (2 * lacked hm K Q α b nx σ N h₀ + 3 / 16 * #I * m * Y ^ 2 + s2 * j) ≤ lacked hm K Q α b nx σ N h₀ := by
  have hY := K.pos
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hI' : (0 : ℝ) < #I := Nat.cast_pos.2 hI
  set Λ := lacked hm K Q α b nx σ N h₀ with hΛ
  have Λ0 : 0 ≤ Λ := lacked_nn hm K hα σ N h₀
  have one : ∀ j ∈ range N, 3 / 64 * (#I * Y) ^ 2 / (2 * Λ + 3 / 16 * #I * m * Y ^ 2 + s2 * j) ≤ ∫ t, toll (lifeAt hm K Q b nx t) σ (only (N - 1 - j) fun n h => lack α b (dir t) h (σ n h)) N h₀ ∂even m := fun j hj => by
    have hjN := mem_range.1 hj
    set q := 2 * Λ + 3 / 16 * #I * m * Y ^ 2 + s2 * j with hq
    have q1 : 3 / 16 * #I * m * Y ^ 2 ≤ q := by have := mul_nonneg h2 (Nat.cast_nonneg (α := ℝ) j); linarith
    have q0 : 0 < q := lt_of_lt_of_le (by positivity) q1
    have h1 := act_floor (α := α) (Q := Q) (b := b) (nx := nx) (D := 3 * #I * Y ^ 2 / (4 * q)) hm K hα I hs (by positivity) (by rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; linarith) σ (N - 1 - j) j h₀
    rw [show N - 1 - j + 1 + j = N by omega, ← hΛ] at h1
    refine le_trans ?_ h1
    have h4 : 2 * Λ + s2 * j ≤ q := by
      have : 0 ≤ 3 / 16 * #I * m * Y ^ 2 := by positivity
      linarith
    have h3 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ (3 * #I * Y ^ 2 / (4 * q)) ^ 2 / (12 * Y ^ 2))
    refine le_trans (le_of_eq ?_) (sub_le_sub_left h3 _)
    field_simp; ring
  refine (sum_le_sum one).trans (le_of_eq ?_)
  have c3 : ∀ r, Continuous fun t => toll (lifeAt hm K Q b nx t) σ (only r fun n h => lack α b (dir t) h (σ n h)) N h₀ := fun r =>
    toll_cont hm K σ (e := fun t => only r fun n h => lack α b (dir t) h (σ n h)) (fun n h => by unfold only; split_ifs; exacts [lack_cont _ _, continuous_const]) _ h₀
  rw [sum_range_reflect fun r => ∫ t, toll (lifeAt hm K Q b nx t) σ (only r fun n h => lack α b (dir t) h (σ n h)) N h₀ ∂even m, ← integral_finsetSum _ fun r _ => fine (c3 r)]
  simp only [toll_acts]; rfl

/-- **A swing across `v` that shows on all of `I`: a logarithm.** `Λ ≥ A / s2 · log (1 + s2 N / (2 Λ + 4 A'))`. -/
theorem floor_log (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (I : Finset (Fin m)) (hI : 0 < #I) (hs : ∀ g u, ∑ i ∈ I, on (φ g u - α g u) i ≤ s2) (h2 : 0 < s2) (σ : ℕ → H → U) (N : ℕ) (h₀ : H) :
    3 / 64 * (#I * Y) ^ 2 / s2 * Real.log (1 + s2 * N / (2 * lacked hm K Q α b nx σ N h₀ + 3 / 16 * #I * m * Y ^ 2)) ≤ lacked hm K Q α b nx σ N h₀ := by
  have hY := K.pos
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hI' : (0 : ℝ) < #I := Nat.cast_pos.2 hI
  refine le_trans ?_ (floor (Q := Q) (b := b) (nx := nx) hm K hα I hI hs h2.le σ N h₀)
  have Λ0 := lacked_nn (Q := Q) (b := b) (nx := nx) hm K hα σ N h₀
  set c := 2 * lacked hm K Q α b nx σ N h₀ + 3 / 16 * #I * m * Y ^ 2 with hc
  have c0 : 0 < c := by have : 0 < 3 / 16 * #I * m * Y ^ 2 := by positivity
                        linarith
  have key : ∀ N : ℕ, Real.log (1 + s2 * N / c) ≤ ∑ j ∈ range N, s2 / (c + s2 * j) := fun N => by
    induction N with
    | zero => simp
    | succ N ih =>
      rw [sum_range_succ]
      have a1 : 0 < 1 + s2 * N / c := by positivity
      have a2 : 0 < c + s2 * N := by positivity
      have e : 1 + s2 * (N + 1 : ℕ) / c = (1 + s2 * N / c) * (1 + s2 / (c + s2 * N)) := by push_cast; field_simp; ring
      rw [e, Real.log_mul a1.ne' (by positivity)]
      have := Real.log_le_sub_one_of_pos (show 0 < 1 + s2 / (c + s2 * N) by positivity)
      linarith
  have h1 := mul_le_mul_of_nonneg_left (key N) (by positivity : 0 ≤ 3 / 64 * (#I * Y) ^ 2 / s2)
  refine h1.trans (le_of_eq ?_)
  rw [mul_sum]; exact sum_congr rfl fun j _ => by field_simp

/-- **Circles on which no swing shows keep the root.** -/
theorem floor_root (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (I : Finset (Fin m)) (hI : 0 < #I) (hs : ∀ g u, ∑ i ∈ I, on (φ g u - α g u) i ≤ 0) (σ : ℕ → H → U) {N : ℕ} (hN : (m * Y) ^ 2 ≤ N) (h₀ : H) :
    0.11 * #I * (Y * √N) ≤ lacked hm K Q α b nx σ N h₀ := by
  have hY := K.pos
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hI' : (0 : ℝ) < #I := Nat.cast_pos.2 hI
  have hN0 : (0 : ℝ) < N := lt_of_lt_of_le (by positivity) hN
  have h1 := floor (Q := Q) (b := b) (nx := nx) hm K hα I hI hs le_rfl σ N h₀
  have Λ0 := lacked_nn (Q := Q) (b := b) (nx := nx) hm K hα σ N h₀
  set Λ := lacked hm K Q α b nx σ N h₀
  simp only [zero_mul, add_zero, sum_const, card_range, nsmul_eq_mul] at h1
  have p : 0 < 2 * Λ + 3 / 16 * #I * m * Y ^ 2 := by have : 0 < 3 / 16 * #I * m * Y ^ 2 := by positivity
                                                     linarith
  rw [mul_div_assoc', div_le_iff₀ p] at h1
  by_contra hc
  have hc := not_le.1 hc
  set x := √(N : ℝ) with hx
  have x2 : x ^ 2 = N := Real.sq_sqrt hN0.le
  have x0 : 0 < x := Real.sqrt_pos.2 hN0
  have hmx : m * Y ≤ x := Real.le_sqrt_of_sq_le hN
  set y := #I * (Y * x) with hy
  have y0 : 0 < y := by positivity
  have hc' : Λ < 0.11 * y := by rw [hy]; linarith
  have h3 : #I * m * Y ^ 2 ≤ y := by
    have := mul_le_mul_of_nonneg_left hmx (by positivity : 0 ≤ #I * Y)
    calc _ = #I * Y * (m * Y) := by ring
      _ ≤ _ := this
      _ = _ := by ring
  have h4 : (N : ℝ) * (3 / 64 * (#I * Y) ^ 2) = 3 / 64 * y ^ 2 := by rw [← x2, hy]; ring
  rw [h4] at h1
  have h5 : Λ * (2 * Λ + 3 / 16 * #I * m * Y ^ 2) ≤ 0.11 * y * (2 * (0.11 * y) + 3 / 16 * y) := by
    refine mul_le_mul hc'.le ?_ p.le (by positivity)
    linarith
  nlinarith [sq_nonneg y, mul_pos y0 y0]
end Floor

/-! ### Gaits, and one agent -/

section Gaits
variable {G U X k : Type*} [Fintype X] [Fintype k] {Q : Map G U X} {φ α : G → U → k → ℝ} {β : G → k → ℝ} {Y τ T J : ℝ} {way : G → Ball k → U}

/-- What the way for `a` is paid along `w` over `K` acts from `g`, in the mean over the draws. -/
def gets (Q : Map G U X) (φ : G → U → k → ℝ) (way : G → Ball k → U) (a : Ball k) (w : k → ℝ) : ℕ → G → ℝ
  | 0, _ => 0
  | K + 1, g => φ g (way g a) ⬝ᵥ w + ∑ x, Q.c g (way g a) x * gets Q φ way a w K (Q.go g (way g a) x)

/-- How far it is from `K a`. -/
def gap (Q : Map G U X) (φ : G → U → k → ℝ) (way : G → Ball k → U) (a : Ball k) (w : k → ℝ) (K : ℕ) (g : G) : ℝ := gets Q φ way a w K g - K * (a.1 ⬝ᵥ w)

/-- **An aim is a way, not a held key.** From any place, over any `K` acts, the way for `a` has a sum of keys within `T` of `K a`, in the mean over the draws. No key need be `a`, and no place need be reached or held. -/
def Goes (Q : Map G U X) (φ : G → U → k → ℝ) (way : G → Ball k → U) (T : ℝ) : Prop := ∀ a w, w ⬝ᵥ w ≤ 1 → ∀ K g, |gap Q φ way a w K g| ≤ T

lemma gap_zero (a : Ball k) (w g) : gap Q φ way a w 0 g = 0 := by simp [gap, gets]

lemma gap_step (a : Ball k) (w K g) : gap Q φ way a w (K + 1) g = φ g (way g a) ⬝ᵥ w - a.1 ⬝ᵥ w + ∑ x, Q.c g (way g a) x * gap Q φ way a w K (Q.go g (way g a) x) := by
  simp only [gap, gets, mul_sub, sum_sub_distrib]; rw [← sum_mul, Q.one]; push_cast; ring

lemma dot_le {a w : k → ℝ} (ha : a ⬝ᵥ a ≤ 1) (hw : w ⬝ᵥ w ≤ 1) : |a ⬝ᵥ w| ≤ 1 := by
  have h1 := dot_nonneg (a - w)
  have h2 := dot_nonneg (a + w)
  simp only [sub_dotProduct, dotProduct_sub, add_dotProduct, dotProduct_add, dotProduct_comm w a] at h1 h2
  exact abs_le.2 ⟨by linarith, by linarith⟩

/-- A way whose part in the ball is always `a` goes. -/
theorem swing_goes (B : Swing Q φ α β τ) (hw : ∀ g a, α g (way g a) = a.1) : Goes Q φ way (2 * τ) := fun a w h1 K g => by
  have key : ∀ (K : ℕ) g, |gap Q φ way a w K g - β g ⬝ᵥ w| ≤ τ := fun K => by
    induction K with
    | zero => intro g; rw [gap_zero, zero_sub, abs_neg]; exact B.near g w h1
    | succ K ih =>
      intro g
      have e : gap Q φ way a w (K + 1) g - β g ⬝ᵥ w = ∑ x, Q.c g (way g a) x * (gap Q φ way a w K (Q.go g (way g a) x) - β (Q.go g (way g a) x) ⬝ᵥ w) := by
        rw [gap_step, B.key, hw]; simp only [mul_sub, sum_sub_distrib]; ring
      rw [e]
      calc _ ≤ ∑ x, |Q.c g (way g a) x * (gap Q φ way a w K (Q.go g (way g a) x) - β (Q.go g (way g a) x) ⬝ᵥ w)| := abs_sum_le_sum_abs _ _
        _ ≤ ∑ x, Q.c g (way g a) x * τ := sum_le_sum fun x _ => by rw [abs_mul, abs_of_nonneg (Q.nn _ _ _)]; exact mul_le_mul_of_nonneg_left (ih _) (Q.nn _ _ _)
        _ = τ := by rw [← sum_mul, Q.one, one_mul]
  have h2 := abs_le.1 (key K g)
  have h3 := abs_le.1 (B.near g w h1)
  exact abs_le.2 ⟨by linarith, by linarith⟩

/-- **How much chance in the moves blurs the sum of keys**, an act: `J`, but for a stock `ψ` that is never more than `T²`. -/
structure Calm (Q : Map G U X) (φ : G → U → k → ℝ) (way : G → Ball k → U) (T J : ℝ) (v : k → ℝ) (ψ : Ball k → ℕ → G → ℝ) : Prop where
  zero : ∀ a g, ψ a 0 g = 0
  nn : ∀ a K g, 0 ≤ ψ a K g
  le : ∀ a K g, ψ a K g ≤ T ^ 2
  step : ∀ a K g, ∑ x, Q.c g (way g a) x * gap Q φ way a v K (Q.go g (way g a) x) ^ 2 - (∑ x, Q.c g (way g a) x * gap Q φ way a v K (Q.go g (way g a) x)) ^ 2 ≤ J + ∑ x, Q.c g (way g a) x * ψ a K (Q.go g (way g a) x) - ψ a (K + 1) g

/-- Moves without chance: none. -/
lemma calm_sure (sure : ∀ g u, ∃ x, Q.c g u x = 1) (v : k → ℝ) : Calm Q φ way T 0 v fun _ _ _ => 0 where
  zero _ _ := rfl
  nn _ _ _ := le_rfl
  le _ _ _ := sq_nonneg T
  step a K g := by
    obtain ⟨x, hx⟩ := sure g (way g a)
    have h0 : ∀ y, y ≠ x → Q.c g (way g a) y = 0 := fun y hy => by
      classical
      have h := Q.one g (way g a)
      rw [← add_sum_erase univ _ (mem_univ x), hx] at h
      exact (sum_eq_zero_iff_of_nonneg fun z _ => Q.nn g (way g a) z).1 (by linarith) y (mem_erase.2 ⟨hy, mem_univ y⟩)
    have h1 : ∀ F : X → ℝ, ∑ y, Q.c g (way g a) y * F y = F x := fun F => by
      rw [sum_eq_single x (fun y _ hy => by rw [h0 y hy, zero_mul]) (by simp), hx, one_mul]
    simp [h1]

/-- Any moves: at most `(Y + 2) T`. -/
lemma calm_any (K : Small φ Y) (go : Goes Q φ way T) {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) : Calm Q φ way T ((Y + 2) * T) v fun a K g => gap Q φ way a v K g ^ 2 where
  zero a g := by simp only [gap_zero]; norm_num
  nn _ _ _ := sq_nonneg _
  le a K g := sq_le_sq' (abs_le.1 (go a v hv K g)).1 (abs_le.1 (go a v hv K g)).2
  step a n g := by
    set M := ∑ x, Q.c g (way g a) x * gap Q φ way a v n (Q.go g (way g a) x) with hM
    have h1 : gap Q φ way a v (n + 1) g = φ g (way g a) ⬝ᵥ v - a.1 ⬝ᵥ v + M := gap_step a v n g
    have h2 := abs_le.1 (go a v hv (n + 1) g)
    have h3 := abs_le.1 (K.half g (way g a) v hv)
    have h4 := abs_le.1 (dot_le a.2 hv)
    set c := φ g (way g a) ⬝ᵥ v - a.1 ⬝ᵥ v
    set z := gap Q φ way a v (n + 1) g
    have T0 : 0 ≤ T := by linarith [h2.1, h2.2]
    have Y0 := K.pos
    have h5 : 2 * z * c ≤ (Y + 2) * T := by
      have : |z * c| ≤ T * (Y / 2 + 1) := by
        rw [abs_mul]; exact mul_le_mul (abs_le.2 h2) (abs_le.2 ⟨by simp only [c]; linarith, by simp only [c]; linarith⟩) (abs_nonneg _) T0
      linarith [(abs_le.1 this).2]
    have h6 : M = z - c := by rw [h1]; ring
    rw [h6]
    nlinarith [sq_nonneg c]

variable [Nonempty k] [DecidableEq k]

/-- The record of `seeks`: the place, the axes done, the acts made for the next one, the sums of pay. -/
abbrev Slate (G k : Type*) := G × ℕ × ℕ × (k → ℝ)

/-- What it writes down: while it asks, the pay of every act goes to the sum of its axis. -/
noncomputable def jot (Q : Map G U X) (Y : ℝ) (r : ℕ) (h : Slate G k) (u : U) (o : X × Bool) : Slate G k :=
  (Q.go h.1 u o.1, if h.2.1 < Fintype.card k then
    (if h.2.2.1 + 1 < r then (h.2.1, h.2.2.1 + 1, h.2.2.2 + (if o.2 then Y else -Y) • (axis h.2.1 : Ball k).1) else (h.2.1 + 1, 0, h.2.2.2 + (if o.2 then Y else -Y) • (axis h.2.1 : Ball k).1))
    else h.2)

/-- **The agent.** The way for each axis, `r` acts each, never stopping between; then for good the way for what the sums point at. -/
noncomputable def seeks (way : G → Ball k → U) (_ : ℕ) (h : Slate G k) : U := way h.1 (if h.2.1 < Fintype.card k then axis h.2.1 else unit h.2.2.2)

variable (K : Small φ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1)

/-- Once it seeks no more. -/
lemma settled (r : ℕ) (S : k → ℝ) (j i : ℕ) (hj : ¬ j < Fintype.card k) : ∀ n g, earn (life Q K hv.le Prod.fst (jot Q Y r)) (seeks way) n (g, j, i, S) = gets Q φ way (unit S) v n g
  | 0, g => rfl
  | n + 1, g => by
    have eu : seeks way n (g, j, i, S) = way g (unit S) := by simp only [seeks]; rw [ite_eq_right hj]
    rw [earn, eu]
    have e : ∀ o : X × Bool, jot Q Y r (g, j, i, S) (way g (unit S)) o = (Q.go g (way g (unit S)) o.1, j, i, S) := fun o => by simp only [jot]; rw [ite_eq_right hj]
    have h1 := mean_pay (Q := Q) (b := Prod.fst) (nx := jot Q Y r) K hv.le (g, j, i, S) (way g (unit S))
    have h2 := mean_place (Q := Q) (b := Prod.fst) (nx := jot Q Y r) K hv.le (g, j, i, S) (way g (unit S)) fun x => gets Q φ way (unit S) v n (Q.go g (way g (unit S)) x)
    simp only [mul_add, sum_add_distrib]
    rw [gets, ← h2]
    refine congrArg₂ _ h1 (sum_congr rfl fun o _ => ?_)
    rw [← settled r S j i hj n, ← e]; rfl

lemma turn_ne {s t : ℕ} (hs : s < Fintype.card k) (ht : t < Fintype.card k) (h : s ≠ t) : turnOf k s ≠ turnOf k t := fun e => h (by
  have := (Fintype.equivFin k).symm.injective e
  simpa [Nat.mod_eq_of_lt hs, Nat.mod_eq_of_lt ht] using this)

lemma goal_off (v : k → ℝ) {s : ℕ} (hs : s < Fintype.card k) {j : ℕ} (hj : j ≤ s) : goal v j (turnOf k s) = 0 := by
  rw [goal, Finset.sum_apply]
  refine sum_eq_zero fun t ht => ?_
  have h1 := mem_range.1 ht
  simp [turn_ne hs (by omega : t < Fintype.card k) (by omega)]

/-- Two draws, the pay's and the move's, not hanging together. -/
lemma two_draws (h : Slate G k) (u : U) {nx : Slate G k → U → X × Bool → Slate G k} (A B w : ℝ) (F : X → ℝ) :
    ∑ o, (life Q K hv.le Prod.fst nx).p h u o * (A + 2 * B * ((if o.2 then Y else -Y) - w + F o.1) + ((if o.2 then Y else -Y) - w + F o.1) ^ 2) =
      A + 2 * B * (φ h.1 u ⬝ᵥ v - w + ∑ x, Q.c h.1 u x * F x) + (φ h.1 u ⬝ᵥ v - w + ∑ x, Q.c h.1 u x * F x) ^ 2 + (Y ^ 2 - (φ h.1 u ⬝ᵥ v) ^ 2) + (∑ x, Q.c h.1 u x * F x ^ 2 - (∑ x, Q.c h.1 u x * F x) ^ 2) := by
  have hY := K.pos
  rw [mean_two]
  set p := φ h.1 u ⬝ᵥ v
  have e : ∀ x, (1 + p / Y) / 2 * (A + 2 * B * ((if (true : Bool) then Y else -Y) - w + F x) + ((if (true : Bool) then Y else -Y) - w + F x) ^ 2) + (1 - p / Y) / 2 * (A + 2 * B * ((if (false : Bool) then Y else -Y) - w + F x) + ((if (false : Bool) then Y else -Y) - w + F x) ^ 2) =
      (A + 2 * B * (p - w) + (p - w) ^ 2 + (Y ^ 2 - p ^ 2)) + 2 * (B + p - w) * F x + F x ^ 2 := fun x => by
    simp only [ite_true, Bool.false_eq_true, ite_false]; field_simp; ring
  change ∑ x, Q.c h.1 u x * ((1 + p / Y) / 2 * _ + (1 - p / Y) / 2 * _) = _
  rw [sum_congr rfl fun x _ => by rw [e x]]
  have e2 : ∀ x, Q.c h.1 u x * ((A + 2 * B * (p - w) + (p - w) ^ 2 + (Y ^ 2 - p ^ 2)) + 2 * (B + p - w) * F x + F x ^ 2) = Q.c h.1 u x * (A + 2 * B * (p - w) + (p - w) ^ 2 + (Y ^ 2 - p ^ 2)) + 2 * (B + p - w) * (Q.c h.1 u x * F x) + Q.c h.1 u x * F x ^ 2 := fun x => by ring
  simp only [e2, sum_add_distrib]
  rw [← sum_mul, Q.one, ← mul_sum]; ring

/-- How far the sums are from `r` times what they should be, with what is to come. -/
noncomputable def astray (Q : Map G U X) (φ : G → U → k → ℝ) (way : G → Ball k → U) (Y T J : ℝ) (v : k → ℝ) (ψ : Ball k → ℕ → G → ℝ) (r : ℕ) (h : Slate G k) : ℝ :=
  let x : Ball k := axis h.2.1
  let D := h.2.2.2 - (r : ℝ) • goal v h.2.1 - (h.2.2.1 * (x.1 ⬝ᵥ v)) • x.1
  let z := gap Q φ way x v (r - h.2.2.1) h.1
  D ⬝ᵥ D + 2 * (D ⬝ᵥ x.1) * z + z ^ 2 - ψ x (r - h.2.2.1) h.1 + (r * (Fintype.card k - h.2.1) - h.2.2.1) * (Y ^ 2 + J) + T ^ 2 * (Fintype.card k - h.2.1)

/-- **What `seeks` loses**, from any of its records. -/
theorem seeks_loss (go : Goes Q φ way T) (hJ : 0 ≤ J) {ψ : Ball k → ℕ → G → ℝ} (calm : Calm Q φ way T J v ψ) {r : ℕ} (hr : 0 < r) : ∀ (n : ℕ) (h : Slate G k), h.2.1 < Fintype.card k → h.2.2.1 < r → (∀ s, h.2.1 < s → s < Fintype.card k → h.2.2.2 (turnOf k s) = 0) →
    0 ≤ astray Q φ way Y T J v ψ r h ∧ n - earn (life Q K hv.le Prod.fst (jot Q Y r)) (seeks way) n h ≤
      2 * (r * (Fintype.card k - h.2.1) - h.2.2.1) - gap Q φ way (axis h.2.1) v (min n (r - h.2.2.1)) h.1 + T * (Fintype.card k - h.2.1) + n * (2 / (r : ℝ) ^ 2 * astray Q φ way Y T J v ψ r h) := by
  have hr' : (0 : ℝ) < r := Nat.cast_pos.2 hr
  have T0 : ∀ g : G, 0 ≤ T := fun g => (abs_nonneg _).trans (go (axis 0 : Ball k) v hv.le 0 g)
  have xx : ∀ l, (axis l : Ball k).1 ⬝ᵥ (axis l : Ball k).1 = 1 := fun l => by simp [axis]
  have nonneg : ∀ h : Slate G k, h.2.1 < Fintype.card k → h.2.2.1 < r → 0 ≤ astray Q φ way Y T J v ψ r h := fun ⟨g, j, i, S⟩ hj hi => by
    simp only at hj hi
    simp only [astray]
    set x : Ball k := axis j
    set D := S - (r : ℝ) • goal v j - (i * (x.1 ⬝ᵥ v)) • x.1
    set z := gap Q φ way x v (r - i) g
    have h1 : 0 ≤ D ⬝ᵥ D + 2 * (D ⬝ᵥ x.1) * z + z ^ 2 := by
      have := dot_nonneg (D + z • x.1)
      simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm x.1 D, x, xx] at this
      linarith
    have h2 := calm.le x (r - i) g
    have h3 : (j : ℝ) + 1 ≤ Fintype.card k := by exact_mod_cast hj
    have h4 : (i : ℝ) ≤ r := by exact_mod_cast hi.le
    have h5 : 0 ≤ (r * ((Fintype.card k : ℝ) - j) - i) * (Y ^ 2 + J) := mul_nonneg (by nlinarith) (by positivity)
    have h6 : T ^ 2 ≤ T ^ 2 * ((Fintype.card k : ℝ) - j) := le_mul_of_one_le_right (sq_nonneg T) (by linarith)
    linarith
  intro n
  induction n with
  | zero =>
    intro ⟨g, j, i, S⟩ hj hi _
    refine ⟨nonneg _ hj hi, ?_⟩
    simp only at hj hi
    simp only [Nat.zero_min, gap_zero, earn, Nat.cast_zero, zero_mul]
    have h3 : (j : ℝ) + 1 ≤ Fintype.card k := by exact_mod_cast hj
    have h4 : (i : ℝ) ≤ r := by exact_mod_cast hi.le
    nlinarith [T0 g]
  | succ n ih =>
    intro ⟨g, j, i, S⟩ hj hi clean
    refine ⟨nonneg _ hj hi, ?_⟩
    have E0 := nonneg (g, j, i, S) hj hi
    simp only at hj hi clean
    set x : Ball k := axis j with hx
    set u := way g x with hu
    set L : Life (Slate G k) U (X × Bool) := life Q K hv.le Prod.fst (jot Q Y r) with hL
    have eu : seeks way n (g, j, i, S) = u := by simp only [seeks]; rw [ite_eq_left hj]
    set w := x.1 ⬝ᵥ v with hw
    have hw1 := abs_le.1 (dot_le x.2 hv.le)
    set E := astray Q φ way Y T J v ψ r (g, j, i, S) with hE
    set D := S - (r : ℝ) • goal v j - (i * w) • x.1 with hD
    have p0 : ∀ o, 0 ≤ L.p (g, j, i, S) u o := L.nn _ _
    have p1 : ∑ o, L.p (g, j, i, S) u o = 1 := L.one _ _
    -- the claim for the record come to
    let R : X × Bool → ℝ := fun o => gap Q φ way x v (min n (r - i - 1)) (Q.go g u o.1)
    let V : X × Bool → ℝ := fun o => (D ⬝ᵥ D + 2 * (D ⬝ᵥ x.1) * ((if o.2 then Y else -Y) - w + gap Q φ way x v (r - i - 1) (Q.go g u o.1)) + ((if o.2 then Y else -Y) - w + gap Q φ way x v (r - i - 1) (Q.go g u o.1)) ^ 2)
      - ψ x (r - i - 1) (Q.go g u o.1) + ((r * (Fintype.card k - j) - i - 1) * (Y ^ 2 + J) + T ^ 2 * (Fintype.card k - j))
    have d1 : ∀ y : ℝ, (D + (y - w) • x.1) ⬝ᵥ (D + (y - w) • x.1) = D ⬝ᵥ D + 2 * (D ⬝ᵥ x.1) * (y - w) + (y - w) ^ 2 := fun y => by
      simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm x.1 D, x, xx]; ring
    have next : ∀ o, n - earn L (seeks way) n (jot Q Y r (g, j, i, S) u o) ≤ 2 * (r * (Fintype.card k - j) - i - 1) - R o + T * (Fintype.card k - j) + n * (2 / (r : ℝ) ^ 2 * V o) := fun o => by
      set y : ℝ := if o.2 then Y else -Y with hy
      set g' := Q.go g u o.1
      by_cases hi1 : i + 1 < r
      · have e : jot Q Y r (g, j, i, S) u o = (g', j, i + 1, S + y • x.1) := by simp only [jot]; rw [ite_eq_left hj, ite_eq_left hi1]
        rw [e]
        have h1 := (ih (g', j, i + 1, S + y • x.1) hj hi1 fun s hs hs' => by
          have hs : j < s := hs
          simp [x, axis, clean s hs hs', turn_ne hs' hj (by omega)]).2
        refine h1.trans (le_of_eq ?_)
        have e2 : S + y • x.1 - (r : ℝ) • goal v j - (((i + 1 : ℕ) : ℝ) * w) • x.1 = D + (y - w) • x.1 := by
          rw [hD]; ext a; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; push_cast; ring
        have e3 : astray Q φ way Y T J v ψ r (g', j, i + 1, S + y • x.1) = V o := by
          simp only [astray, V]
          rw [← hx, ← hw, e2, d1, show r - (i + 1) = r - i - 1 by omega]
          simp only [add_dotProduct, smul_dotProduct, smul_eq_mul, x, xx]; push_cast; ring
        rw [e3]
        simp only [R]
        rw [show r - (i + 1) = r - i - 1 by omega]; push_cast; ring
      · have hir : i + 1 = r := by omega
        have hir' : (i : ℝ) + 1 = r := by exact_mod_cast hir
        have e : jot Q Y r (g, j, i, S) u o = (g', j + 1, 0, S + y • x.1) := by simp only [jot]; rw [ite_eq_left hj, ite_eq_right hi1]
        have r0 : r - i - 1 = 0 := by omega
        have e2 : S + y • x.1 - (r : ℝ) • goal v (j + 1) = D + (y - w) • x.1 := by
          have : goal v (j + 1) = goal v j + w • x.1 := by rw [goal, sum_range_succ, ← goal]; simp [hw, hx, axis]
          rw [hD, this, ← hir']; ext a; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
        have eV : V o = (D + (y - w) • x.1) ⬝ᵥ (D + (y - w) • x.1) + ((r * (Fintype.card k - j) - r) * (Y ^ 2 + J) + T ^ 2 * (Fintype.card k - j)) := by
          simp only [V]; rw [r0, gap_zero, calm.zero, d1, ← hir']; ring
        have eR : R o = 0 := by simp only [R]; rw [r0, Nat.min_zero, gap_zero]
        rw [e, eV, eR]
        by_cases hj1 : j + 1 < Fintype.card k
        · have h1 := (ih (g', j + 1, 0, S + y • x.1) hj1 hr fun s hs hs' => by
            have hs : j + 1 < s := hs
            simp [x, axis, clean s (by omega) hs', turn_ne hs' hj (by omega)]).2
          refine h1.trans ?_
          set x' : Ball k := axis (j + 1) with hx'
          have h0 : (D + (y - w) • x.1) ⬝ᵥ x'.1 = 0 := by
            rw [← e2]
            have := clean (j + 1) (by omega) hj1
            simp [x', x, axis, this, goal_off v hj1 le_rfl, turn_ne hj1 hj (by omega)]
          have g1 := abs_le.1 (go x' v hv.le (min n r) g')
          have g2 := abs_le.1 (go x' v hv.le r g')
          have g3 : gap Q φ way x' v r g' ^ 2 ≤ T ^ 2 := sq_le_sq' g2.1 g2.2
          have e3 : astray Q φ way Y T J v ψ r (g', j + 1, 0, S + y • x.1) ≤ (D + (y - w) • x.1) ⬝ᵥ (D + (y - w) • x.1) + ((r * (Fintype.card k - j) - r) * (Y ^ 2 + J) + T ^ 2 * (Fintype.card k - j)) := by
            simp only [astray]
            rw [← hx', Nat.cast_zero, zero_mul, zero_smul, sub_zero, e2, h0, Nat.sub_zero]
            have := calm.nn x' r g'
            push_cast; linarith
          have g4 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left e3 (by positivity : 0 ≤ 2 / (r : ℝ) ^ 2)) (Nat.cast_nonneg (α := ℝ) n)
          simp only [Nat.sub_zero]
          push_cast
          linarith
        · have hjd : j + 1 = Fintype.card k := by omega
          have hjd' : (Fintype.card k : ℝ) = j + 1 := by exact_mod_cast hjd.symm
          have h1 := settled (Q := Q) (way := way) K hv r (S + y • x.1) (j + 1) 0 hj1 n g'
          rw [h1]
          have h2 := unit_near hr' hv (S + y • x.1)
          have eg : goal v (j + 1) = v := by have := goal_round v 1; rwa [one_mul, Nat.cast_one, one_smul, ← hjd] at this
          rw [eg] at e2
          rw [e2] at h2
          have h3 := mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg (α := ℝ) n)
          have h4 := (abs_le.1 (go (unit (S + y • x.1)) v hv.le n g')).1
          have h5 := mul_nonneg (Nat.cast_nonneg (α := ℝ) n) (mul_nonneg (by positivity : 0 ≤ 2 / (r : ℝ) ^ 2) (sq_nonneg T))
          simp only [gap] at h4
          rw [hjd', show (i : ℝ) = r - 1 by linarith]
          linarith
    -- the means
    have hc := gap_step (Q := Q) (φ := φ) (way := way) x v
    have m1 : ∑ o, L.p (g, j, i, S) u o * R o = gap Q φ way x v (min (n + 1) (r - i)) g - (φ g u ⬝ᵥ v - w) := by
      have := mean_place (Q := Q) (b := Prod.fst) (nx := jot Q Y r) K hv.le (g, j, i, S) u fun y => gap Q φ way x v (min n (r - i - 1)) (Q.go g u y)
      refine this.trans ?_
      rw [show min (n + 1) (r - i) = min n (r - i - 1) + 1 by omega, hc]; ring
    have m2 : ∑ o, L.p (g, j, i, S) u o * V o ≤ E := by
      have h1 := two_draws (Q := Q) K hv (g, j, i, S) u (nx := jot Q Y r) (D ⬝ᵥ D) (D ⬝ᵥ x.1) w fun y => gap Q φ way x v (r - i - 1) (Q.go g u y)
      have h2 := mean_place (Q := Q) (b := Prod.fst) (nx := jot Q Y r) K hv.le (g, j, i, S) u fun y => ψ x (r - i - 1) (Q.go g u y)
      have h3 := calm.step x (r - i - 1) g
      have h4 := hc (r - i - 1) g
      rw [show r - i - 1 + 1 = r - i by omega] at h3 h4
      have split : ∀ (W : X × Bool → ℝ) (P : X × Bool → ℝ) (c : ℝ), ∑ o, L.p (g, j, i, S) u o * (W o - P o + c) = ∑ o, L.p (g, j, i, S) u o * W o - ∑ o, L.p (g, j, i, S) u o * P o + c := fun W P c => by
        simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib]; rw [← sum_mul, p1, one_mul]
      refine (split (fun o => D ⬝ᵥ D + 2 * (D ⬝ᵥ x.1) * ((if o.2 then Y else -Y) - w + gap Q φ way x v (r - i - 1) (Q.go g u o.1)) + ((if o.2 then Y else -Y) - w + gap Q φ way x v (r - i - 1) (Q.go g u o.1)) ^ 2)
        (fun o => ψ x (r - i - 1) (Q.go g u o.1)) _).trans_le ?_
      refine (congrArg₂ (fun a b => a - b + _) h1 h2).trans_le ?_
      simp only
      rw [hE]
      simp only [astray]
      rw [← hx, ← hw, ← hD, h4]
      nlinarith [sq_nonneg (φ g u ⬝ᵥ v)]
    have m3 := mean_pay (Q := Q) (b := Prod.fst) (nx := jot Q Y r) K hv.le (g, j, i, S) u
    have s1 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (next o) (p0 o)
    have s2 : ∑ o, L.p (g, j, i, S) u o * (2 * (r * (Fintype.card k - j) - i - 1) - R o + T * (Fintype.card k - j) + n * (2 / (r : ℝ) ^ 2 * V o)) =
        2 * (r * (Fintype.card k - j) - i - 1) - ∑ o, L.p (g, j, i, S) u o * R o + T * (Fintype.card k - j) + n * (2 / (r : ℝ) ^ 2 * ∑ o, L.p (g, j, i, S) u o * V o) := by
      have : ∀ o, L.p (g, j, i, S) u o * (2 * (r * (Fintype.card k - j) - i - 1) - R o + T * (Fintype.card k - j) + n * (2 / (r : ℝ) ^ 2 * V o)) =
        L.p (g, j, i, S) u o * (2 * (r * (Fintype.card k - j) - i - 1) + T * (Fintype.card k - j)) - L.p (g, j, i, S) u o * R o + n * (2 / (r : ℝ) ^ 2) * (L.p (g, j, i, S) u o * V o) := fun o => by ring
      simp only [this, sum_add_distrib, sum_sub_distrib]; rw [← sum_mul, p1, ← mul_sum]; ring
    rw [s2, m1] at s1
    have s3 : ((n + 1 : ℕ) : ℝ) - earn L (seeks way) (n + 1) (g, j, i, S) = 1 - φ g u ⬝ᵥ v + ∑ o, L.p (g, j, i, S) u o * (n - earn L (seeks way) n (jot Q Y r (g, j, i, S) u o)) := by
      rw [earn, eu]
      simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib]
      rw [← sum_mul, p1]
      change _ - (∑ o, L.p (g, j, i, S) u o * (if o.2 then Y else -Y) + ∑ o, L.p (g, j, i, S) u o * earn L (seeks way) n (jot Q Y r (g, j, i, S) u o)) = _
      rw [m3]; push_cast; ring
    rw [s3]
    have s4 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left m2 (by positivity : 0 ≤ 2 / (r : ℝ) ^ 2)) (Nat.cast_nonneg (α := ℝ) n)
    have s5 : 0 ≤ 2 / (r : ℝ) ^ 2 * E := mul_nonneg (by positivity) E0
    simp only
    push_cast
    linarith
end Gaits

/-! ### Within a constant -/

section Most
variable {G U X k : Type*} [Fintype X] [Fintype k] [Nonempty k] [DecidableEq k] {Q : Map G U X} {φ : G → U → k → ℝ} {Y T J Z : ℝ} {way : G → Ball k → U}

/-- **What `seeks` loses at most in a whole life**, beside 1 an act. -/
theorem seeks_most (K : Small φ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) (go : Goes Q φ way T) (hJ : 0 ≤ J) (hZ : 0 < Z) (hZ2 : Y ^ 2 + J ≤ Z ^ 2) {ψ : Ball k → ℕ → G → ℝ} (calm : Calm Q φ way T J v ψ) {N : ℕ} (hN : 0 < N) (g₀ : G) :
    N - earn (life Q K hv.le Prod.fst (jot Q Y ⌈Z * √N⌉₊)) (seeks way) N (g₀, 0, 0, 0) ≤
      4 * Fintype.card k * (Z * √N) + 2 * Fintype.card k + (Fintype.card k + 1) * T + 2 * (Fintype.card k + 1) * T ^ 2 / Z ^ 2 := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have x0 : 0 < Z * √N := mul_pos hZ (Real.sqrt_pos.2 hN')
  have x2 : (Z * √N) ^ 2 = Z ^ 2 * N := by rw [mul_pow, Real.sq_sqrt hN'.le]
  set r := ⌈Z * √(N : ℝ)⌉₊ with hr
  have r1 : Z * √N ≤ r := Nat.le_ceil _
  have r2 : (r : ℝ) < Z * √N + 1 := Nat.ceil_lt_add_one x0.le
  set x := Z * √(N : ℝ)
  have r0 : (0 : ℝ) < r := x0.trans_le r1
  set d := Fintype.card k with hd
  have d0 : 0 < d := Fintype.card_pos
  have h1 := (seeks_loss (Q := Q) K hv go hJ calm (Nat.cast_pos.1 r0) N (g₀, 0, 0, 0) d0 (Nat.cast_pos.1 r0) fun _ _ _ => rfl).2
  simp only [Nat.sub_zero, Nat.cast_zero, sub_zero] at h1
  have g1 := abs_le.1 (go (axis 0) v hv.le (min N r) g₀)
  have g2 := abs_le.1 (go (axis 0) v hv.le r g₀)
  have h2 : astray Q φ way Y T J v ψ r (g₀, 0, 0, 0) ≤ r * d * Z ^ 2 + (d + 1) * T ^ 2 := by
    have e : (0 : k → ℝ) - (r : ℝ) • goal v 0 - (((0 : ℕ) : ℝ) * ((axis 0 : Ball k).1 ⬝ᵥ v)) • (axis 0 : Ball k).1 = 0 := by simp [goal]
    simp only [astray]
    rw [e]
    simp only [zero_dotProduct, Nat.cast_zero, sub_zero, mul_zero, zero_mul, zero_add, Nat.sub_zero]
    have := calm.nn (axis 0) r g₀
    have g3 : gap Q φ way (axis 0) v r g₀ ^ 2 ≤ T ^ 2 := sq_le_sq' g2.1 g2.2
    have := mul_le_mul_of_nonneg_left hZ2 (by positivity : 0 ≤ (r : ℝ) * d)
    linarith
  have h3 : N * (2 / (r : ℝ) ^ 2 * astray Q φ way Y T J v ψ r (g₀, 0, 0, 0)) ≤ 2 * d * x + 2 * (d + 1) * T ^ 2 / Z ^ 2 := by
    refine (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 2 / (r : ℝ) ^ 2)) hN'.le).trans ?_
    have e : N * (2 / (r : ℝ) ^ 2 * (r * d * Z ^ 2 + (d + 1) * T ^ 2)) = 2 * d * (x ^ 2 / r) + 2 * (d + 1) * T ^ 2 * (N / (r : ℝ) ^ 2) := by rw [x2]; field_simp
    rw [e]
    have a1 : x ^ 2 / r ≤ x := by rw [div_le_iff₀ r0, sq]; exact mul_le_mul_of_nonneg_left r1 x0.le
    have a2 : N / (r : ℝ) ^ 2 ≤ 1 / Z ^ 2 := by
      rw [div_le_div_iff₀ (by positivity) (by positivity), one_mul, mul_comm, ← x2]; exact pow_le_pow_left₀ x0.le r1 2
    have b1 := mul_le_mul_of_nonneg_left a1 (by positivity : 0 ≤ 2 * (d : ℝ))
    have b2 := mul_le_mul_of_nonneg_left a2 (by positivity : 0 ≤ 2 * ((d : ℝ) + 1) * T ^ 2)
    rw [mul_one_div] at b2
    exact add_le_add b1 b2
  have h4 := mul_le_mul_of_nonneg_left r2.le (by positivity : 0 ≤ 2 * (d : ℝ))
  linarith [g1.1]
end Most

section Within
open MeasureTheory Complex
variable {G U X H : Type*} [Fintype X] {m : ℕ} {Q : Map G U X} {φ α : G → U → Fin m × Bool → ℝ} {β : G → Fin m × Bool → ℝ} {Y τ J Z : ℝ} {b : H → G} {nx : H → U → X × Bool → H} {way : G → Ball (Fin m × Bool) → U}

/-- Lives too short to find `v`. -/
theorem floor_short (hm : 0 < m) (K : Small φ Y) (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (I : Finset (Fin m)) (hI : 0 < #I) (hs : ∀ g u, ∑ i ∈ I, on (φ g u - α g u) i ≤ 0) (σ : ℕ → H → U) {N : ℕ} (hN : (N : ℝ) ≤ (m * Y) ^ 2) (h₀ : H) :
    0.11 * (#I / m) * N ≤ lacked hm K Q α b nx σ N h₀ := by
  have hY := K.pos
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hI' : (0 : ℝ) < #I := Nat.cast_pos.2 hI
  have h1 := floor (Q := Q) (b := b) (nx := nx) hm K hα I hI hs le_rfl σ N h₀
  have Λ0 := lacked_nn (Q := Q) (b := b) (nx := nx) hm K hα σ N h₀
  set Λ := lacked hm K Q α b nx σ N h₀
  simp only [zero_mul, add_zero, sum_const, card_range, nsmul_eq_mul] at h1
  have w0 : 0 < #I * m * Y ^ 2 := by positivity
  have p : 0 < 2 * Λ + 3 / 16 * #I * m * Y ^ 2 := by linarith
  rw [mul_div_assoc', div_le_iff₀ p] at h1
  by_contra hc
  have hc := not_le.1 hc
  have N0 : (0 : ℝ) < N := by by_contra h; have : (N : ℝ) = 0 := le_antisymm (not_lt.1 h) (Nat.cast_nonneg _); rw [this, mul_zero] at hc; linarith
  have h2 : (#I / m : ℝ) * N ≤ #I * m * Y ^ 2 := by
    refine (mul_le_mul_of_nonneg_left hN (by positivity)).trans (le_of_eq ?_); field_simp
  have h3 : Λ * (2 * Λ + 3 / 16 * #I * m * Y ^ 2) ≤ 0.11 * (#I / m) * N * (0.4075 * (#I * m * Y ^ 2)) := mul_le_mul hc.le (by linarith) p.le (by positivity)
  have e : 0.11 * (#I / m : ℝ) * N * (0.4075 * (#I * m * Y ^ 2)) = 0.044825 * (N * (#I * Y) ^ 2) := by field_simp; ring
  rw [e] at h3
  have : 0 < N * (#I * Y) ^ 2 := by positivity
  linarith

/-- One who is told `v` and goes the way for it earns 1 an act, but for `2 τ`. -/
theorem told_near (B : Swing Q φ α β τ) (hw : ∀ g a, α g (way g a) = a.1) {v : Fin m × Bool → ℝ} (hv : v ⬝ᵥ v = 1) (N : ℕ) (g : G) : |gets Q φ way ⟨v, hv.le⟩ v N g - N| ≤ 2 * τ := by
  have h := swing_goes B hw ⟨v, hv.le⟩ v hv.le N g
  simp only [gap, hv, mul_one] at h; exact h

/-- What any agent loses beside 1 an act, in the mean over the prior. -/
lemma lost_least (hm : 0 < m) (K : Small φ Y) (B : Swing Q φ α β τ) (hb : ∀ h u o, b (nx h u o) = Q.go (b h) u o.1) (σ : ℕ → H → U) (N : ℕ) (h₀ : H) :
    lacked hm K Q α b nx σ N h₀ - 2 * τ ≤ ∫ t, (N - earn (lifeAt hm K Q b nx t) σ N h₀) ∂even m := by
  have c4 : Continuous fun t => toll (lifeAt hm K Q b nx t) σ (fun n h => lack α b (dir t) h (σ n h)) N h₀ := toll_cont hm K σ (e := fun t n h => lack α b (dir t) h (σ n h)) (fun n h => lack_cont _ _) _ h₀
  have h1 := integral_mono (μ := even m) ((fine c4).sub (integrable_const (2 * τ))) (fine ((continuous_const (y := (N : ℝ))).sub (earn_cont hm K σ N h₀))) fun t => by
    have a1 := (abs_le.1 (comes_to K (dir_sq hm t).le B hb σ N h₀)).2
    have a2 := (abs_le.1 (B.near (b h₀) (dir t) (dir_sq hm t).le)).2
    change toll (lifeAt hm K Q b nx t) σ (fun n h => lack α b (dir t) h (σ n h)) N h₀ - 2 * τ ≤ N - earn (lifeAt hm K Q b nx t) σ N h₀
    simp only [lifeAt]
    linarith
  rw [integral_sub' (fine c4) (integrable_const _)] at h1
  simp only [integral_const, probReal_univ, one_smul] at h1
  exact h1

/-- **Within a constant, for every long life.** The lead of any agent at all, told `v` or not, over `seeks` in any world is at most a constant times what any agent `σ` loses in the mean over the prior beside 1 an act, which is what one earns who is told (`told_near`). `Z² ≥ Y² + J`, `J` the blur by chance in the moves: 0 without chance (`calm_sure`), else at most `2 (Y + 2) τ` (`calm_any`). -/
theorem ratio_gait (hm : 0 < m) (K : Small φ Y) (hY : 2 ≤ Y) (B : Swing Q φ α β τ) (hw : ∀ g a, α g (way g a) = a.1) (I : Finset (Fin m)) (hI : 0 < #I) (hs : ∀ g u, ∑ i ∈ I, on (φ g u - α g u) i ≤ 0)
    (hJ : 0 ≤ J) (hZ : 0 < Z) (hZ2 : Y ^ 2 + J ≤ Z ^ 2) (calm : ∀ v : Fin m × Bool → ℝ, v ⬝ᵥ v ≤ 1 → ∃ ψ, Calm Q φ way (2 * τ) J v ψ) {N : ℕ} (hN : (m * Y) ^ 2 ≤ N) (hτ : 400 * τ ≤ #I * (Y * √N))
    (hb : ∀ h u o, b (nx h u o) = Q.go (b h) u o.1) (σ : ℕ → H → U) (h₀ : H) (g₀ : G)
    {H' : Type*} {b' : H' → G} {nx' : H' → U → X × Bool → H'} (hb' : ∀ h u o, b' (nx' h u o) = Q.go (b' h) u o.1) (π : ℕ → H' → U) (h' : H') (t : Fin m → Circle) :
    haveI : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
    earn (lifeAt hm K Q b' nx' t) π N h' - earn (lifeAt hm K Q Prod.fst (jot Q Y ⌈Z * √N⌉₊) t) (seeks way) N (g₀, 0, 0, 0) ≤
      m / #I * (10 + 80 * (Z / Y) + 80 * (τ / (Y * √N)) + 240 * (τ ^ 2 / (Z ^ 2 * (Y * √N)))) * ∫ t, (N - earn (lifeAt hm K Q b nx t) σ N h₀) ∂even m := by
  have hY0 := K.pos
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hI' : (0 : ℝ) < #I := Nat.cast_pos.2 hI
  have hN0 : (0 : ℝ) < N := lt_of_lt_of_le (by positivity) hN
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
  have τ0 : 0 ≤ τ := (abs_nonneg _).trans (B.near g₀ 0 (by simp))
  have hv := dir_sq hm t
  obtain ⟨ψ, hψ⟩ := calm (dir t) hv.le
  have h1 := seeks_most (Q := Q) K hv (swing_goes B hw) hJ hZ hZ2 hψ (Nat.cast_pos.1 hN0) g₀
  have h2 := no_more (Q := Q) K hv.le B hv hb' π N h'
  have h3 := lost_least hm K B hb σ N h₀
  have h4 := floor_root (Q := Q) (b := b) (nx := nx) hm K B.ball I hI hs σ hN h₀
  have ed : (Fintype.card (Fin m × Bool) : ℝ) = 2 * m := by simp [mul_comm]
  rw [ed] at h1
  set W := ∫ t, (N - earn (lifeAt hm K Q b nx t) σ N h₀) ∂even m
  set x := √(N : ℝ)
  have x0 : 0 < x := Real.sqrt_pos.2 hN0
  have hx : m * Y ≤ x := Real.le_sqrt_of_sq_le hN
  have h5 : 0.1 * #I * (Y * x) ≤ W := by linarith
  have h6 : 4 ≤ Y * x := by nlinarith
  set C := 10 + 80 * (Z / Y) + 80 * (τ / (Y * x)) + 240 * (τ ^ 2 / (Z ^ 2 * (Y * x))) with hC
  have C0 : 0 ≤ C := by positivity
  have h7 : m * (Y * x + 8 * (Z * x) + 8 * τ + 24 * τ ^ 2 / Z ^ 2) ≤ m / #I * C * W := by
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left h5 (by positivity))
    rw [hC]; field_simp; ring
  refine le_trans ?_ h7
  have h8 : 0 ≤ τ ^ 2 / Z ^ 2 := by positivity
  have e1 : 2 * (2 * (m : ℝ) + 1) * (2 * τ) ^ 2 / Z ^ 2 = 8 * (2 * m + 1) * (τ ^ 2 / Z ^ 2) := by ring
  rw [e1] at h1
  rw [mul_div_assoc]
  have g1 := mul_le_mul_of_nonneg_right hm1 τ0
  have g2 := mul_le_mul_of_nonneg_right hm1 h8
  have g3 := mul_le_mul_of_nonneg_left h6 (by positivity : (0 : ℝ) ≤ m)
  have e2 : earn (lifeAt hm K Q Prod.fst (jot Q Y ⌈Z * x⌉₊) t) (seeks way) N (g₀, 0, 0, 0) = earn (life Q K hv.le Prod.fst (jot Q Y ⌈Z * x⌉₊)) (seeks way) N (g₀, 0, 0, 0) := rfl
  rw [e2]
  change earn (lifeAt hm K Q b' nx' t) π N h' ≤ N + 2 * τ at h2
  linarith

/-- **And for every short one**, where any gait will do. -/
theorem ratio_short (hm : 0 < m) (K : Small φ Y) (B : Swing Q φ α β τ) (hw : ∀ g a, α g (way g a) = a.1) (I : Finset (Fin m)) (hI : 0 < #I) (hs : ∀ g u, ∑ i ∈ I, on (φ g u - α g u) i ≤ 0)
    {N : ℕ} (hN : (N : ℝ) ≤ (m * Y) ^ 2) (hτ : 400 * τ ≤ #I / m * N)
    (hb : ∀ h u o, b (nx h u o) = Q.go (b h) u o.1) (σ : ℕ → H → U) (h₀ : H) (g₀ : G) (a : Ball (Fin m × Bool))
    {H' : Type*} {b' : H' → G} {nx' : H' → U → X × Bool → H'} (hb' : ∀ h u o, b' (nx' h u o) = Q.go (b' h) u o.1) (π : ℕ → H' → U) (h' : H') (t : Fin m → Circle) :
    earn (lifeAt hm K Q b' nx' t) π N h' - gets Q φ way a (dir t) N g₀ ≤ 20.1 * (m / #I) * ∫ t, (N - earn (lifeAt hm K Q b nx t) σ N h₀) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hI' : (0 : ℝ) < #I := Nat.cast_pos.2 hI
  have hv := dir_sq hm t
  have h1 := (abs_le.1 (swing_goes B hw a (dir t) hv.le N g₀)).1
  have h2 := no_more (Q := Q) K hv.le B hv hb' π N h'
  have h3 := lost_least hm K B hb σ N h₀
  have h4 := floor_short (Q := Q) (b := b) (nx := nx) hm K B.ball I hI hs σ hN h₀
  have h5 := (abs_le.1 (dot_le a.2 hv.le)).1
  set W := ∫ t, (N - earn (lifeAt hm K Q b nx t) σ N h₀) ∂even m
  have q0 : 0 ≤ (#I / m : ℝ) * N := by positivity
  have h6 : 0.1 * (#I / m) * N ≤ W := by linarith
  have h7 := mul_le_mul_of_nonneg_left h6 (by positivity : (0 : ℝ) ≤ 20.1 * (m / #I))
  have e : 20.1 * (m / #I : ℝ) * (0.1 * (#I / m) * N) = 2.01 * N := by field_simp; ring
  rw [e] at h7
  refine le_trans ?_ h7
  have h8 : (#I / m : ℝ) * N ≤ N := mul_le_of_le_one_left (Nat.cast_nonneg _) ((div_le_one hm').2 (by exact_mod_cast (card_le_univ I).trans (by simp)))
  have h9 := mul_le_mul_of_nonneg_left h5 (Nat.cast_nonneg (α := ℝ) N)
  simp only [gap] at h1
  change earn (lifeAt hm K Q b' nx' t) π N h' ≤ N + 2 * τ at h2
  linarith
end Within

/-! ### A wheel -/

section Wheel
variable {k : Type*} [Fintype k] [DecidableEq k] {s p Y : ℝ} {c : ℕ → k}

/-- **A wheel.** The place is how far it has turned. An act stays, or turns with an aim; a turn slips with chance `p`. -/
def wheel (k : Type*) [Fintype k] {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) : Map ℕ (Bool × Ball k) Bool where
  c _ u x := if u.1 then (if x then 1 - p else p) else (if x then 0 else 1)
  go j _ x := if x then j + 1 else j
  nn _ u x := by split_ifs <;> linarith
  one _ u := by rw [Fintype.sum_bool]; cases u.1 <;> simp

/-- The side a key leans to: `c 0` forth, `c 0` back, `c 1` forth, and on. -/
def lean (c : ℕ → k) (j : ℕ) : k → ℝ := (if j % 2 = 0 then 1 else -1 : ℝ) • Pi.single (c (j / 2)) 1

/-- Its keys. To stay pays nothing. A turn with aim `a` has the key `a`, and a lean that the next turn takes back. -/
def spoke (c : ℕ → k) (s p : ℝ) (j : ℕ) (u : Bool × Ball k) : k → ℝ := if u.1 then u.2.1 + ((1 - p) * s) • lean c j else 0

/-- Its part in the ball. -/
def hub (_ : ℕ) (u : Bool × Ball k) : k → ℝ := if u.1 then u.2.1 else 0

/-- What the wheel holds back. -/
def back (c : ℕ → k) (s : ℝ) (j : ℕ) : k → ℝ := if j % 2 = 0 then 0 else -(s • Pi.single (c (j / 2)) 1)

lemma one_le {w : k → ℝ} (hw : w ⬝ᵥ w ≤ 1) (i : k) : |w i| ≤ 1 := by
  rw [← sq_le_one_iff_abs_le_one, sq]; exact (single_le_sum (f := fun i => w i * w i) (fun i _ => mul_self_nonneg _) (mem_univ i)).trans hw

lemma lean_dot (j : ℕ) (w : k → ℝ) : lean c j ⬝ᵥ w = (if j % 2 = 0 then 1 else -1) * w (c (j / 2)) := by rw [lean, smul_dotProduct, single_one_dotProduct, smul_eq_mul]

lemma lean_back (j : ℕ) (w : k → ℝ) : s * (lean c j ⬝ᵥ w) = back c s j ⬝ᵥ w - back c s (j + 1) ⬝ᵥ w := by
  rw [lean_dot]
  rcases Nat.mod_two_eq_zero_or_one j with h | h
  · simp [back, h, show (j + 1) % 2 = 1 by omega, show (j + 1) / 2 = j / 2 by omega]
  · simp [back, h, show (j + 1) % 2 = 0 by omega]

lemma wheel_swing (h0 : 0 ≤ p) (h1 : p ≤ 1) (hs : 0 ≤ s) : Swing (wheel k h0 h1) (spoke c s p) hub (back c s) s where
  ball j u := by unfold hub; split_ifs; exacts [u.2.2, by simp]
  key j u w := by
    rcases u with ⟨_ | _, a⟩
    · simp [spoke, hub, wheel]
    · have := lean_back (c := c) (s := s) j w
      simp only [spoke, hub, wheel, ite_true, Fintype.sum_bool, Bool.false_eq_true, ite_false, add_dotProduct, smul_dotProduct, smul_eq_mul]
      linear_combination (1 - p) * this
  near j w hw := by
    unfold back; split_ifs
    · simpa using hs
    · have := mul_le_mul_of_nonneg_left (one_le hw (c (j / 2))) hs
      simpa [abs_mul, abs_of_nonneg hs] using this

lemma wheel_small (h0 : 0 ≤ p) (h1 : p ≤ 1) (hs : 0 ≤ s) (hY : 2 * (1 + s) ≤ Y) : Small (spoke (k := k) c s p) Y where
  pos := by linarith
  half j u v hv := by
    rcases u with ⟨_ | _, a⟩
    · simp [spoke]; linarith
    · have a1 := abs_le.1 (dot_le a.2 hv)
      have a2 : |lean c j ⬝ᵥ v| ≤ 1 := by rw [lean_dot]; split_ifs <;> simpa using one_le hv (c (j / 2))
      have a3 : |(1 - p) * s * (lean c j ⬝ᵥ v)| ≤ s := by
        rw [abs_mul, abs_of_nonneg (mul_nonneg (by linarith) hs)]
        exact (mul_le_mul (mul_le_of_le_one_left hs (by linarith)) a2 (abs_nonneg _) hs).trans (mul_one s).le
      have a4 := abs_le.1 a3
      simp only [spoke, ite_true, add_dotProduct, smul_dotProduct, smul_eq_mul]
      exact abs_le.2 ⟨by linarith, by linarith⟩

/-- **One must move to be paid**: nothing is earned that stays. -/
theorem wheel_still {H : Type*} {b : H → ℕ} {nx : H → Bool × Ball k → Bool × Bool → H} (h0 : 0 ≤ p) (h1 : p ≤ 1) (K : Small (spoke (k := k) c s p) Y) {v : k → ℝ} (hv : v ⬝ᵥ v ≤ 1) (σ : ℕ → H → Bool × Ball k) (still : ∀ n h, (σ n h).1 = false) :
    ∀ n h, earn (life (wheel k h0 h1) K hv b nx) σ n h = 0
  | 0, _ => rfl
  | n + 1, h => by
    have h2 := mean_pay (Q := wheel k h0 h1) (b := b) (nx := nx) K hv h (σ n h)
    rw [earn]; simp only [wheel_still h0 h1 K hv σ still n, add_zero]
    refine h2.trans ?_
    simp [spoke, still]

/-- The way for an aim: turn, always. -/
def roll (_ : ℕ) (a : Ball k) : Bool × Ball k := (true, a)

/-- No key of the way for `a` need be `a`, nor in the ball: with aim `lean` its length is `1 + (1 - p) s`. -/
lemma wheel_long (j : ℕ) (hj : j % 2 = 0) : spoke c s p j (roll j ⟨Pi.single (c (j / 2)) 1, by simp⟩) = (1 + (1 - p) * s) • Pi.single (c (j / 2)) 1 := by
  simp [spoke, roll, lean, hj, add_smul]
end Wheel

section WheelFloor
variable {m : ℕ} {s p Y : ℝ} {c : ℕ → Fin m × Bool}

lemma lean_on (I : Finset (Fin m)) (hp0 : 0 ≤ p) (hp : p ≤ 1) (hs : 0 ≤ s) (j : ℕ) (u : Bool × Ball (Fin m × Bool)) : ∑ i ∈ I, on (spoke c s p j u - hub j u) i ≤ if (c (j / 2)).1 ∈ I then s ^ 2 else 0 := by
  rcases u with ⟨_ | _, a⟩
  · simp only [spoke, hub, Bool.false_eq_true, ite_false]; simp [on]; positivity
  · have e : ∀ i, on (spoke c s p j (true, a) - hub j (true, a)) i = if (c (j / 2)).1 = i then ((1 - p) * s) ^ 2 else 0 := fun i => by
      simp only [spoke, hub, ite_true, add_sub_cancel_left, on, lean, Pi.smul_apply, smul_eq_mul, Pi.single_apply]
      obtain ⟨x, y⟩ := c (j / 2)
      by_cases h : x = i
      · subst h; cases y <;> split_ifs <;> simp_all
      · have h' : ¬ i = x := fun e => h e.symm
        simp [h, h']
    simp only [e, sum_ite_eq]
    split_ifs
    · exact pow_le_pow_left₀ (mul_nonneg (by linarith) hs) (mul_le_of_le_one_left hs (by linarith)) 2
    · exact le_rfl
end WheelFloor

/-! ### An agent that listens to the swing -/

section Listens
variable {k : Type*} [Fintype k] [DecidableEq k] [Nonempty k] {s Y : ℝ}

/-- If, on what can be met, `Φ` doesn't grow in the mean, and bounds what is asked for at the act with `r` to come. -/
lemma toll_met {H A O : Type*} [Fintype O] {L : Life H A O} {σ : ℕ → H → A} {e : ℕ → H → ℝ} {r : ℕ} (Φ : H → ℝ) (P : ℕ → H → Prop) (last : ∀ h, P r h → e r h ≤ Φ h)
    (step : ∀ n h, r < n → P n h → (∀ o, L.p h (σ n h) o ≠ 0 → P (n - 1) (L.next h (σ n h) o)) ∧ ∑ o, L.p h (σ n h) o * Φ (L.next h (σ n h) o) ≤ Φ h) : ∀ n h, P (r + n) h → toll L σ (only r e) (r + n + 1) h ≤ Φ h
  | 0, h, hP => by
    have z : ∀ n ≤ r, ∀ h, toll L σ (only r e) n h = 0 := fun n => by
      induction n with
      | zero => exact fun _ _ => rfl
      | succ n ih => intro hn h; rw [toll]; simp only [ih (by omega), mul_zero, sum_const_zero, add_zero]; exact ite_eq_right (by omega)
    rw [add_zero] at hP ⊢
    rw [toll]; simp only [z r le_rfl, mul_zero, sum_const_zero, add_zero]
    exact (ite_eq_left rfl : only r e r h = e r h).trans_le (last h hP)
  | n + 1, h, hP => by
    obtain ⟨h1, h2⟩ := step _ h (by omega) hP
    rw [toll, show only r e (r + (n + 1)) h = 0 from ite_eq_right (by omega), zero_add]
    refine (sum_le_sum fun o _ => ?_).trans h2
    by_cases hp : L.p h (σ (r + (n + 1)) h) o = 0
    · rw [hp, zero_mul, zero_mul]
    · exact mul_le_mul_of_nonneg_left (toll_met Φ P last step n _ (h1 o hp)) (L.nn _ _ _)

/-- Turns always; adds each pay to the sum of the side its key leans to, with the sign of the lean; and once a round aims where the sums point. The record: the place, the sums at the last round's end, the sums. -/
noncomputable def listen (Y : ℝ) (h : ℕ × (k → ℝ) × (k → ℝ)) (_ : Bool × Ball k) (o : Bool × Bool) : ℕ × (k → ℝ) × (k → ℝ) :=
  let S := h.2.2 + (if o.2 then Y else -Y) • lean (turnOf k) h.1
  (if o.1 then h.1 + 1 else h.1, if (h.1 + 1) % (2 * Fintype.card k) = 0 then S else h.2.1, S)

noncomputable def listens (_ : ℕ) (h : ℕ × (k → ℝ) × (k → ℝ)) : Bool × Ball k := (true, unit h.2.1)

/-- What the sums come to, but for what `v` pays the aim. -/
noncomputable def tour (v : k → ℝ) (j : ℕ) : k → ℝ := ∑ t ∈ range j, v (turnOf k (t / 2)) • Pi.single (turnOf k (t / 2)) 1

lemma tour_round (v : k → ℝ) (T : ℕ) : tour v (2 * Fintype.card k * T) = (2 * T : ℝ) • v := by
  have h1 : ∀ l, tour v (2 * l) = (2 : ℝ) • goal v l := fun l => by
    induction l with
    | zero => simp [tour, goal]
    | succ l ih =>
      rw [show 2 * (l + 1) = 2 * l + 1 + 1 by ring, tour, sum_range_succ, sum_range_succ, ← tour, ih, goal, goal, sum_range_succ, show 2 * l / 2 = l by omega, show (2 * l + 1) / 2 = l by omega, smul_add, two_smul ℝ (v _ • _), add_assoc]
  rw [show 2 * Fintype.card k * T = 2 * (T * Fintype.card k) by ring, h1, goal_round, smul_smul]

/-- How far the sums are off. -/
noncomputable def slack (s : ℝ) (v : k → ℝ) (h : ℕ × (k → ℝ) × (k → ℝ)) : k → ℝ := h.2.2 - s • tour v h.1 - (if h.1 % 2 = 0 then 0 else (unit h.2.1).1 ⬝ᵥ v) • Pi.single (turnOf k (h.1 / 2)) 1

lemma slack_step (v : k → ℝ) (h : ℕ × (k → ℝ) × (k → ℝ)) (y : Bool) : slack s v (listen Y h (listens 0 h) (true, y)) = slack s v h + ((if y then Y else -Y) - spoke (turnOf k) s 0 h.1 (listens 0 h) ⬝ᵥ v) • lean (turnOf k) h.1 := by
  obtain ⟨j, S₀, S⟩ := h
  have et : tour v (j + 1) = tour v j + v (turnOf k (j / 2)) • Pi.single (turnOf k (j / 2)) 1 := by rw [tour, sum_range_succ, ← tour]
  have ek : spoke (turnOf k) s 0 j (listens 0 (j, S₀, S)) ⬝ᵥ v = (unit S₀).1 ⬝ᵥ v + s * ((if j % 2 = 0 then 1 else -1) * v (turnOf k (j / 2))) := by
    simp only [spoke, listens, ite_true, sub_zero, one_mul, add_dotProduct, smul_dotProduct, lean_dot, smul_eq_mul]
  simp only [ek]
  generalize hz : (if y then Y else -Y) = z
  simp only [slack, listen, ite_true, hz, et]
  rcases Nat.mod_two_eq_zero_or_one j with e | e
  · have h1 : ¬ (j + 1) % (2 * Fintype.card k) = 0 := fun h => by have := Nat.dvd_of_mod_eq_zero h; have := (Dvd.intro _ rfl : 2 ∣ 2 * Fintype.card k).trans this; omega
    simp only [e, ite_true, h1, ite_false, show (j + 1) % 2 = 1 by omega, one_ne_zero, show (j + 1) / 2 = j / 2 by omega, lean]
    ext i; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
  · simp only [e, one_ne_zero, ite_false, show (j + 1) % 2 = 0 by omega, ite_true, lean]
    ext i; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring

variable (hs : 0 < s) (hY : 2 * (1 + s) ≤ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1)

/-- The wheel without slips, its keys leaning to every side in turn. -/
noncomputable def round (k : Type*) [Fintype k] [DecidableEq k] [Nonempty k] {s Y : ℝ} (hs : 0 < s) (hY : 2 * (1 + s) ≤ Y) {v : k → ℝ} (hv : v ⬝ᵥ v = 1) {H : Type*} (b : H → ℕ) (nx : H → Bool × Ball k → Bool × Bool → H) : Life H (Bool × Ball k) (Bool × Bool) :=
  life (wheel k le_rfl zero_le_one) (wheel_small (c := turnOf k) le_rfl zero_le_one hs.le hY) hv.le b nx

/-- One act of `listens`, `J` turns made. -/
lemma listens_one (r J : ℕ) : toll (round k hs hY hv Prod.fst (listen Y)) listens (only r fun n h => lack hub Prod.fst v h (listens n h)) (r + J + 1) (0, 0, 0) ≤
    if J / (2 * Fintype.card k) = 0 then 2 else Fintype.card k * Y ^ 2 / (s ^ 2 * (J / (2 * Fintype.card k) : ℕ)) := by
  set d := Fintype.card k with hd
  have d0 : 0 < d := Fintype.card_pos
  have hd' : (0 : ℝ) < d := Nat.cast_pos.2 d0
  set T := J / (2 * d) with hT
  have el : ∀ n (h : ℕ × (k → ℝ) × (k → ℝ)), lack hub Prod.fst v h (listens n h) = 1 - (unit h.2.1).1 ⬝ᵥ v := fun n h => by simp [lack, hub, listens]
  have T1 : 2 * d * T ≤ J := Nat.mul_div_le _ _
  have T2 : J < 2 * d * (T + 1) := Nat.lt_mul_div_succ J (by positivity)
  set L := round k hs hY hv Prod.fst (listen Y) with hL
  have only_true : ∀ (h : ℕ × (k → ℝ) × (k → ℝ)) n (F : Bool × Bool → ℝ), ∑ o, L.p h (listens n h) o * F o = (1 + spoke (turnOf k) s 0 h.1 (listens 0 h) ⬝ᵥ v / Y) / 2 * F (true, true) + (1 - spoke (turnOf k) s 0 h.1 (listens 0 h) ⬝ᵥ v / Y) / 2 * F (true, false) := fun h n F => by
    refine (mean_two _ hv.le h (listens n h) F).trans ?_
    simp [wheel, listens]
  split_ifs with h0
  · refine toll_met (fun _ => 2) (fun _ _ => True) (fun h _ => ?_) (fun n h _ _ => ⟨fun _ _ => trivial, ?_⟩) J _ trivial
    · rw [el]; linarith [(abs_le.1 (dot_le (unit h.2.1).2 hv.le)).1]
    · rw [← sum_mul, L.one, one_mul]
  · have hT0 : (0 : ℝ) < T := Nat.cast_pos.2 (Nat.pos_of_ne_zero h0)
    have hr : 0 < 2 * s * T := by positivity
    have hY0 : 0 < Y := by linarith
    let sq' : (k → ℝ) → ℝ := fun z => z ⬝ᵥ z
    let F : ℕ × (k → ℝ) × (k → ℝ) → ℝ := fun h => if 2 * d * T ≤ h.1 then sq' (h.2.1 - (2 * s * T) • v) else sq' (slack s v h) + (2 * d * T - h.1) * Y ^ 2
    -- at the end of the round
    have ends : ∀ h : ℕ × (k → ℝ) × (k → ℝ), h.1 = 2 * d * T → h.2.1 = h.2.2 → F h = sq' (slack s v h) := fun ⟨j, S₀, S⟩ e1 e2 => by
      simp only at e1 e2
      subst e1; subst e2
      simp only [F, le_refl, ite_true, slack]
      rw [ite_eq_left (show 2 * d * T % 2 = 0 by rw [mul_assoc]; exact Nat.mul_mod_right _ _), tour_round, zero_smul, sub_zero, smul_smul]; congr 3; ring
    have main := toll_met (L := L) (σ := listens) (e := fun n h => lack hub Prod.fst v h (listens n h)) (r := r) (fun h => 2 / (2 * s * T) ^ 2 * F h) (fun n h => h.1 + n = J + r) (fun h hP => by
        have hj : h.1 = J := by omega
        rw [el]
        refine (unit_near hr hv h.2.1).trans (le_of_eq ?_)
        simp only [F]; rw [ite_eq_left (by omega)])
      (fun n h hn hP => by
        obtain ⟨j, S₀, S⟩ := h
        simp only at hP
        have hj : j + 1 ≤ J := by omega
        set q := spoke (turnOf k) s 0 j (listens 0 (j, S₀, S)) ⬝ᵥ v with hq
        refine ⟨fun o ho => ?_, ?_⟩
        · obtain ⟨x, y⟩ := o
          cases x
          · exact absurd (by simp [L, round, life, wheel, listens]) ho
          · change j + 1 + (n - 1) = J + r; omega
        · rw [only_true]
          have hz : ∀ y, L.next (j, S₀, S) (listens n (j, S₀, S)) (true, y) = listen Y (j, S₀, S) (listens 0 (j, S₀, S)) (true, y) := fun y => rfl
          rw [hz, hz]
          have q0 : (1 + q / Y) / 2 + (1 - q / Y) / 2 = 1 := by ring
          rw [← hq]
          have low : ∀ A B C : ℝ, (1 + q / Y) / 2 * A + (1 - q / Y) / 2 * B ≤ C → (1 + q / Y) / 2 * (2 / (2 * s * T) ^ 2 * A) + (1 - q / Y) / 2 * (2 / (2 * s * T) ^ 2 * B) ≤ 2 / (2 * s * T) ^ 2 * C := fun A B C h => by
            have := mul_le_mul_of_nonneg_left h (by positivity : 0 ≤ 2 / (2 * s * T) ^ 2)
            linarith
          refine low _ _ _ ?_
          by_cases hjT : 2 * d * T ≤ j
          · have hne : ¬ (j + 1) % (2 * d) = 0 := fun h => by
              obtain ⟨x, hx⟩ := Nat.dvd_of_mod_eq_zero h
              have a1 : T < x := lt_of_mul_lt_mul_left (by omega : 2 * d * T < 2 * d * x) (Nat.zero_le _)
              have a2 : x < T + 1 := lt_of_mul_lt_mul_left (by omega : 2 * d * x < 2 * d * (T + 1)) (Nat.zero_le _)
              omega
            have e : ∀ y, F (listen Y (j, S₀, S) (listens 0 (j, S₀, S)) (true, y)) = F (j, S₀, S) := fun y => by
              simp only [F, listen, ite_true]
              rw [ite_eq_left (by omega), ite_eq_right hne, ite_eq_left hjT]
            rw [e, e, ← add_mul, q0, one_mul]
          · have e : ∀ y, F (listen Y (j, S₀, S) (listens 0 (j, S₀, S)) (true, y)) = sq' (slack s v (j, S₀, S) + ((if y then Y else -Y) - q) • lean (turnOf k) j) + (2 * d * T - (j + 1)) * Y ^ 2 := fun y => by
              have st := slack_step (s := s) (Y := Y) v (j, S₀, S) y
              rw [← hq] at st
              by_cases h1 : j + 1 = 2 * d * T
              · rw [ends _ h1 (by simp only [listen]; exact ite_eq_left (by rw [h1]; exact Nat.mul_mod_right _ _)), st]
                have : (j : ℝ) + 1 = 2 * d * T := by exact_mod_cast h1
                rw [this]; ring
              · simp only [F]
                rw [ite_eq_right (show ¬ 2 * d * T ≤ (listen Y (j, S₀, S) (listens 0 (j, S₀, S)) (true, y)).1 by change ¬ _ ≤ j + 1; omega), st]
                change _ + (2 * d * T - ((j + 1 : ℕ) : ℝ)) * Y ^ 2 = _
                push_cast; ring
            have ll : lean (turnOf k) j ⬝ᵥ lean (turnOf k) j = 1 := by rw [lean_dot]; simp only [lean]; split_ifs <;> simp
            have e2 : ∀ z : ℝ, sq' (slack s v (j, S₀, S) + z • lean (turnOf k) j) = sq' (slack s v (j, S₀, S)) + 2 * z * (slack s v (j, S₀, S) ⬝ᵥ lean (turnOf k) j) + z ^ 2 := fun z => by
              simp only [sq', add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm (lean (turnOf k) j) (slack s v _), ll]; ring
            have e3 : F (j, S₀, S) = sq' (slack s v (j, S₀, S)) + (2 * d * T - j) * Y ^ 2 := ite_eq_right hjT
            rw [e, e, e2, e2, e3]
            simp only [ite_true, Bool.false_eq_true, ite_false]
            set A := sq' (slack s v (j, S₀, S))
            set B := slack s v (j, S₀, S) ⬝ᵥ lean (turnOf k) j
            have e4 : (1 + q / Y) / 2 * (A + 2 * (Y - q) * B + (Y - q) ^ 2 + (2 * d * T - (j + 1)) * Y ^ 2) + (1 - q / Y) / 2 * (A + 2 * (-Y - q) * B + (-Y - q) ^ 2 + (2 * d * T - (j + 1)) * Y ^ 2) = A + (2 * d * T - j) * Y ^ 2 - q ^ 2 := by field_simp; ring
            rw [e4]; linarith [sq_nonneg q]) J (0, 0, 0) (by simp only; omega)
    refine main.trans (le_of_eq ?_)
    have : F (0, 0, 0) = 2 * d * T * Y ^ 2 := by
      have hT' := Nat.pos_of_ne_zero h0
      simp only [F]
      rw [ite_eq_right (show ¬ 2 * d * T ≤ 0 by have := Nat.mul_pos (Nat.mul_pos two_pos d0) hT'; omega)]
      simp [slack, tour, sq']
    rw [this]; field_simp

/-- **Who listens loses a logarithm.** -/
theorem listens_most {N : ℕ} (hN : 0 < N) : toll (round k hs hY hv Prod.fst (listen Y)) listens (fun n h => lack hub Prod.fst v h (listens n h)) N (0, 0, 0) ≤
    4 * Fintype.card k + 2 * Fintype.card k ^ 2 * Y ^ 2 / s ^ 2 * (1 + Real.log N) := by
  set d := Fintype.card k with hd
  have d0 : 0 < d := Fintype.card_pos
  let g : ℕ → ℝ := fun T => if T = 0 then 2 else d * Y ^ 2 / (s ^ 2 * T)
  have g0 : ∀ T, 0 ≤ g T := fun T => by simp only [g]; split_ifs <;> positivity
  rw [← toll_acts, ← sum_range_reflect]
  have h1 : ∀ J ∈ range N, toll (round k hs hY hv Prod.fst (listen Y)) listens (only (N - 1 - J) fun n h => lack hub Prod.fst v h (listens n h)) N (0, 0, 0) ≤ g (J / (2 * d)) := fun J hJ => by
    have := listens_one hs hY hv (N - 1 - J) J
    rwa [show N - 1 - J + J + 1 = N by have := mem_range.1 hJ; omega] at this
  refine (sum_le_sum h1).trans ?_
  have h2 : ∀ M, ∑ J ∈ range (2 * d * M), g (J / (2 * d)) = 2 * d * ∑ T ∈ range M, g T := fun M => by
    induction M with
    | zero => simp
    | succ M ih =>
      rw [Nat.mul_succ, sum_range_add, ih, sum_range_succ, mul_add]; congr 1
      rw [sum_congr rfl fun x hx => by rw [Nat.mul_add_div (by positivity), Nat.div_eq_of_lt (mem_range.1 hx), add_zero]]
      simp
  refine (sum_le_sum_of_subset_of_nonneg (range_subset_range.2 (Nat.le_mul_of_pos_left N (by positivity : 0 < 2 * d))) fun J _ _ => g0 _).trans ?_
  rw [h2]
  obtain ⟨M, rfl⟩ : ∃ M, N = M + 1 := ⟨N - 1, by omega⟩
  rw [sum_range_succ']
  have h3 : ∑ T ∈ range M, g (T + 1) = d * Y ^ 2 / s ^ 2 * ∑ T ∈ range M, 1 / ((T : ℝ) + 1) := by
    rw [mul_sum]
    refine sum_congr rfl fun T _ => ?_
    simp only [g, Nat.succ_ne_zero, ite_false]; push_cast; field_simp
  have h4 : ∑ T ∈ range M, 1 / ((T : ℝ) + 1) ≤ 1 + Real.log (M + 1 : ℕ) := by
    have key : ∀ M : ℕ, ∑ T ∈ range (M + 1), 1 / ((T : ℝ) + 1) ≤ 1 + Real.log (M + 1 : ℕ) := fun M => by
      induction M with
      | zero => simp
      | succ M ih =>
        rw [sum_range_succ]
        have a1 : (0 : ℝ) < (M + 1 : ℕ) := by positivity
        have a2 : (0 : ℝ) < (M + 1 + 1 : ℕ) := by positivity
        have a3 := Real.one_sub_inv_le_log_of_pos (div_pos a2 a1)
        rw [Real.log_div a2.ne' a1.ne', inv_div] at a3
        have a4 : 1 - ((M + 1 : ℕ) : ℝ) / (M + 1 + 1 : ℕ) = 1 / (((M + 1 : ℕ) : ℝ) + 1) := by push_cast; field_simp; ring
        linarith
    exact (sum_le_sum_of_subset_of_nonneg (range_subset_range.2 M.le_succ) fun T _ _ => by positivity).trans (key M)
  rw [h3, show g 0 = 2 from ite_eq_left rfl]
  have h5 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ 2 * (d : ℝ) * (d * Y ^ 2 / s ^ 2))
  have e : 2 * (d : ℝ) ^ 2 * Y ^ 2 / s ^ 2 * (1 + Real.log (M + 1 : ℕ)) = 2 * (d : ℝ) * (d * Y ^ 2 / s ^ 2) * (1 + Real.log (M + 1 : ℕ)) := by ring
  rw [e]; linarith
end Listens

/-! ### Where the root ends -/

section Ends
open MeasureTheory Complex
variable {G U X H : Type*} [Fintype X] {m : ℕ} {Q : Map G U X} {φ α : G → U → Fin m × Bool → ℝ} {Y s2 : ℝ} {b : H → G} {nx : H → U → X × Bool → H}

/-- What a key leans off its part in the ball, on all circles, is the square of the distance. If the part is a unit vector and the lean is across it, `s2` is the key's length squared less 1. -/
lemma on_all (z : Fin m × Bool → ℝ) : ∑ i, on z i = z ⬝ᵥ z := by
  simp only [on, dotProduct, Fintype.sum_prod_type, Fintype.sum_bool]; exact sum_congr rfl fun i _ => by ring

lemma across {x a : Fin m × Bool → ℝ} (ha : a ⬝ᵥ a = 1) (h : (x - a) ⬝ᵥ a = 0) : ∑ i, on (x - a) i = x ⬝ᵥ x - 1 := by
  rw [on_all]; simp only [sub_dotProduct, dotProduct_sub, dotProduct_comm a x] at h ⊢; linarith

/-- **Up to `√N = #I Y / s2` the root stands**, whatever swings. -/
theorem floor_until (hm : 0 < m) (K : Small φ Y) (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (I : Finset (Fin m)) (hI : 0 < #I) (hs : ∀ g u, ∑ i ∈ I, on (φ g u - α g u) i ≤ s2) (h2 : 0 ≤ s2) (σ : ℕ → H → U) {N : ℕ} (hN : (m * Y) ^ 2 ≤ N) (hN2 : s2 * √N ≤ #I * Y) (h₀ : H) :
    0.037 * #I * (Y * √N) ≤ lacked hm K Q α b nx σ N h₀ := by
  have hY := K.pos
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hI' : (0 : ℝ) < #I := Nat.cast_pos.2 hI
  have hN0 : (0 : ℝ) < N := lt_of_lt_of_le (by positivity) hN
  have h1 := floor (Q := Q) (b := b) (nx := nx) hm K hα I hI hs h2 σ N h₀
  have Λ0 := lacked_nn (Q := Q) (b := b) (nx := nx) hm K hα σ N h₀
  set Λ := lacked hm K Q α b nx σ N h₀
  set x := √(N : ℝ) with hx
  have x2 : x ^ 2 = N := Real.sq_sqrt hN0.le
  have x0 : 0 < x := Real.sqrt_pos.2 hN0
  have hmx : m * Y ≤ x := Real.le_sqrt_of_sq_le hN
  set y := #I * (Y * x) with hy
  have y0 : 0 < y := by positivity
  have h3 : #I * m * Y ^ 2 ≤ y := by
    have := mul_le_mul_of_nonneg_left hmx (by positivity : 0 ≤ #I * Y)
    calc _ = #I * Y * (m * Y) := by ring
      _ ≤ _ := this
      _ = _ := by ring
  have h4 : s2 * N ≤ y := by
    have := mul_le_mul_of_nonneg_right hN2 x0.le
    calc _ = s2 * x * x := by rw [← x2]; ring
      _ ≤ _ := this
      _ = _ := by ring
  have w0 : 0 < #I * m * Y ^ 2 := by positivity
  have p : 0 < 2 * Λ + 1.1875 * y := by positivity
  have h5 : N * (3 / 64 * (#I * Y) ^ 2 / (2 * Λ + 1.1875 * y)) ≤ Λ := by
    refine le_trans ?_ h1
    rw [← nsmul_eq_mul, ← card_range N, ← sum_const, card_range]
    refine sum_le_sum fun j hj => div_le_div_of_nonneg_left (by positivity) (by positivity) ?_
    have : s2 * j ≤ s2 * N := mul_le_mul_of_nonneg_left (by exact_mod_cast (mem_range.1 hj).le) h2
    linarith
  rw [mul_div_assoc', div_le_iff₀ p] at h5
  have h6 : (N : ℝ) * (3 / 64 * (#I * Y) ^ 2) = 3 / 64 * y ^ 2 := by rw [← x2, hy]; ring
  rw [h6] at h5
  by_contra hc
  have hc' : Λ < 0.037 * y := by rw [hy]; linarith [not_le.1 hc]
  have h7 : Λ * (2 * Λ + 1.1875 * y) ≤ 0.037 * y * (2 * (0.037 * y) + 1.1875 * y) := mul_le_mul hc'.le (by linarith) p.le (by positivity)
  nlinarith [mul_pos y0 y0]

/-- **After it, a logarithm**: `(#I Y)² / s2 · log N`, for lives long beside `m Y` and `s2`. -/
theorem floor_long (hm : 0 < m) (K : Small φ Y) (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (I : Finset (Fin m)) (hI : 0 < #I) (hs : ∀ g u, ∑ i ∈ I, on (φ g u - α g u) i ≤ s2) (h2 : 0 < s2) (σ : ℕ → H → U) {N : ℕ} (hN0 : 0 < N) (hN : #I * m * Y ^ 2 ≤ s2 * √N) (hN2 : (#I * Y) ^ 2 * Real.log N ≤ s2 ^ 2 * √N) (h₀ : H) :
    3 / 128 * (#I * Y) ^ 2 / s2 * Real.log N ≤ lacked hm K Q α b nx σ N h₀ := by
  have hY := K.pos
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hI' : (0 : ℝ) < #I := Nat.cast_pos.2 hI
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have h1 := floor_log (Q := Q) (b := b) (nx := nx) hm K hα I hI hs h2 σ N h₀
  have Λ0 := lacked_nn (Q := Q) (b := b) (nx := nx) hm K hα σ N h₀
  set Λ := lacked hm K Q α b nx σ N h₀
  set x := √(N : ℝ) with hx
  have x2 : x ^ 2 = N := Real.sq_sqrt hN'.le
  have x0 : 0 < x := Real.sqrt_pos.2 hN'
  have w0 : 0 < 3 / 16 * #I * m * Y ^ 2 := by positivity
  have p : 0 < 2 * Λ + 3 / 16 * #I * m * Y ^ 2 := by linarith
  rcases le_total (2 * Λ + 3 / 16 * #I * m * Y ^ 2) (s2 * x) with h | h
  · refine le_trans ?_ h1
    have h3 : x ≤ 1 + s2 * N / (2 * Λ + 3 / 16 * #I * m * Y ^ 2) := by
      have : x ≤ s2 * N / (2 * Λ + 3 / 16 * #I * m * Y ^ 2) := by
        rw [le_div_iff₀ p, ← x2]; have := mul_le_mul_of_nonneg_left h x0.le; linarith
      linarith
    have h4 := Real.log_le_log x0 h3
    have h5 : Real.log N = 2 * Real.log x := by rw [← x2, Real.log_pow]; norm_num
    have h6 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ 3 / 64 * (#I * Y) ^ 2 / s2)
    refine le_trans (le_of_eq ?_) h6
    rw [h5]; ring
  · have h3 : 3 / 128 * (#I * Y) ^ 2 / s2 * Real.log N ≤ 3 / 128 * (s2 * x) := by
      rw [div_mul_eq_mul_div, div_le_iff₀ h2]; linarith
    have : 0 < s2 * x := by positivity
    linarith
end Ends

section WheelBoth
variable {m : ℕ} {s Y p : ℝ}

/-- **A wheel that leans to every side: a logarithm is lost, not a root**, and both ends are here: no agent loses less than `3/128 (m Y / s)² log N`, long lives, and `listens` in no world more than `8 (m Y / s)² (1 + log N) + 8 m + s`. -/
theorem wheel_log (hm : 0 < m) (hs : 0 < s) (hY : 2 * (1 + s) ≤ Y) {N : ℕ} (hN0 : 0 < N) :
    haveI : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
    (∀ {H : Type*} {b : H → ℕ} {nx : H → Bool × Ball (Fin m × Bool) → Bool × Bool → H} (σ : ℕ → H → Bool × Ball (Fin m × Bool)) (h₀ : H), (m * Y) ^ 2 ≤ s ^ 2 * √N → (m * Y) ^ 2 * Real.log N ≤ (s ^ 2) ^ 2 * √N →
      3 / 128 * (m * Y) ^ 2 / s ^ 2 * Real.log N ≤ lacked hm (wheel_small (c := turnOf (Fin m × Bool)) le_rfl zero_le_one hs.le hY) (wheel _ le_rfl zero_le_one) hub b nx σ N h₀) ∧
    ∀ {v : Fin m × Bool → ℝ} (hv : v ⬝ᵥ v = 1), N - earn (round _ hs hY hv Prod.fst (listen Y)) listens N (0, 0, 0) ≤ 8 * (m * Y) ^ 2 / s ^ 2 * (1 + Real.log N) + 8 * m + s := by
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm⟩, true⟩
  refine ⟨fun {H b nx} σ h₀ h1 h2 => ?_, fun {v} hv => ?_⟩
  · have h := floor_long (Q := wheel (Fin m × Bool) le_rfl zero_le_one) (b := b) (nx := nx) (α := hub) (s2 := s ^ 2) hm (wheel_small (c := turnOf (Fin m × Bool)) le_rfl zero_le_one hs.le hY) (wheel_swing (c := turnOf (Fin m × Bool)) le_rfl zero_le_one hs.le).ball univ (by simpa using hm)
      (fun g u => (lean_on univ le_rfl zero_le_one hs.le g u).trans (by simp)) (by positivity) σ hN0 (by rw [card_univ, Fintype.card_fin]; linarith) (by rw [card_univ, Fintype.card_fin]; exact h2) h₀
    rwa [card_univ, Fintype.card_fin] at h
  · have h1 := listens_most hs hY hv hN0
    have h2 := (abs_le.1 (comes_to (wheel_small (c := turnOf (Fin m × Bool)) le_rfl zero_le_one hs.le hY) hv.le (wheel_swing le_rfl zero_le_one hs.le) (b := Prod.fst) (nx := listen Y) (fun h u o => by obtain ⟨_ | _, y⟩ := o <;> rfl) listens N (0, 0, 0))).1
    have ed : (Fintype.card (Fin m × Bool) : ℝ) = 2 * m := by simp [mul_comm]
    rw [ed] at h1
    have e : back (turnOf (Fin m × Bool)) s 0 ⬝ᵥ v = 0 := by simp [back]
    simp only at h2
    rw [e] at h2
    have e2 : 2 * (2 * (m : ℝ)) ^ 2 * Y ^ 2 / s ^ 2 * (1 + Real.log N) = 8 * (m * Y) ^ 2 / s ^ 2 * (1 + Real.log N) := by ring
    rw [e2] at h1
    simp only [round] at h1 ⊢
    linarith

/-- **A wheel that leans to one circle only, with slips: `seeks` is within 282 of any agent.** Nobody who stays is paid (`wheel_still`). -/
theorem wheel_ratio (hm : 2 ≤ m) (h0 : 0 ≤ p) (h1 : p ≤ 1) (hs : 0 ≤ s) (hY : 2 * (1 + s) ≤ Y) {N : ℕ} (hN : (m * Y) ^ 2 ≤ N) (hN2 : 40000 ≤ N)
    {H : Type*} {b : H → ℕ} {nx : H → Bool × Ball (Fin m × Bool) → Bool × Bool → H} (hb : ∀ h u o, b (nx h u o) = (wheel (Fin m × Bool) h0 h1).go (b h) u o.1) (σ : ℕ → H → Bool × Ball (Fin m × Bool)) (h₀ : H)
    {H' : Type*} {b' : H' → ℕ} {nx' : H' → Bool × Ball (Fin m × Bool) → Bool × Bool → H'} (hb' : ∀ h u o, b' (nx' h u o) = (wheel (Fin m × Bool) h0 h1).go (b' h) u o.1) (π : ℕ → H' → Bool × Ball (Fin m × Bool)) (h' : H') (t : Fin m → Circle) :
    haveI : Nonempty (Fin m × Bool) := ⟨⟨0, by omega⟩, true⟩
    let K := wheel_small (c := fun i => ((⟨0, by omega⟩ : Fin m), i % 2 == 0)) h0 h1 hs hY
    earn (lifeAt (by omega) K (wheel _ h0 h1) b' nx' t) π N h' - earn (lifeAt (by omega) K (wheel _ h0 h1) Prod.fst (jot (wheel _ h0 h1) Y ⌈1.415 * Y * √N⌉₊) t) (seeks roll) N (0, 0, 0, 0) ≤
      282 * ∫ t, (N - earn (lifeAt (by omega) K (wheel _ h0 h1) b nx t) σ N h₀) ∂even m := by
  have hm0 : 0 < m := by omega
  have : Nonempty (Fin m × Bool) := ⟨⟨0, hm0⟩, true⟩
  intro K
  have B := wheel_swing (k := Fin m × Bool) (c := fun i => ((⟨0, hm0⟩ : Fin m), i % 2 == 0)) h0 h1 hs
  have hw : ∀ g (a : Ball (Fin m × Bool)), hub g (roll g a) = a.1 := fun g a => rfl
  have hY2 : 2 ≤ Y := by linarith
  have hY0 : 0 < Y := by linarith
  have eI : #((univ : Finset (Fin m)).erase ⟨0, hm0⟩) = m - 1 := by simp [card_erase_of_mem]
  have eI' : ((#((univ : Finset (Fin m)).erase ⟨0, hm0⟩) : ℕ) : ℝ) = m - 1 := by rw [eI, Nat.cast_sub (by omega), Nat.cast_one]
  have m2 : (2 : ℝ) ≤ m := by exact_mod_cast hm
  have x2 : (200 : ℝ) ≤ √N := Real.le_sqrt_of_sq_le (by norm_num; exact_mod_cast hN2)
  have hsY : s ≤ Y / 2 := by linarith
  have yx : 200 * Y ≤ Y * √N := by have := mul_le_mul_of_nonneg_left x2 hY0.le; linarith
  have h := ratio_gait (J := (Y + 2) * (2 * s)) (Z := 1.415 * Y) hm0 K hY2 B hw (univ.erase ⟨0, hm0⟩) (by rw [eI]; omega) (fun g u => (lean_on _ h0 h1 hs g u).trans (by simp)) (by positivity) (by positivity) (by nlinarith)
    (fun v hv => ⟨_, calm_any K (swing_goes B hw) hv⟩) hN (by
      rw [eI']; have : Y * √N ≤ (m - 1) * (Y * √N) := le_mul_of_one_le_left (by positivity) (by linarith)
      linarith) hb σ h₀ 0 hb' π h' t
  refine h.trans ?_
  have h3 := lost_least (nx := nx) hm0 K B hb σ N h₀
  have h4 := floor_root (Q := wheel (Fin m × Bool) h0 h1) (b := b) (nx := nx) hm0 K B.ball (univ.erase ⟨0, hm0⟩) (by rw [eI]; omega) (fun g u => (lean_on _ h0 h1 hs g u).trans (by simp)) σ hN h₀
  rw [eI'] at h4 ⊢
  refine mul_le_mul_of_nonneg_right ?_ (by
    have : Y * √N ≤ (m - 1) * (Y * √N) := le_mul_of_one_le_left (by positivity) (by linarith)
    linarith)
  have a1 : (m : ℝ) / (m - 1) ≤ 2 := by rw [div_le_iff₀ (by linarith)]; linarith
  have a2 : 1.415 * Y / Y = 1.415 := by field_simp
  have a3 : s / (Y * √N) ≤ 1 / 400 := by rw [div_le_div_iff₀ (by positivity) (by norm_num)]; linarith
  have a4 : s ^ 2 / ((1.415 * Y) ^ 2 * (Y * √N)) ≤ 1 / 400 := by
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    have b1 : s ^ 2 ≤ (Y / 2) ^ 2 := pow_le_pow_left₀ hs hsY 2
    have b2 : (400 : ℝ) ≤ Y * √N := by linarith
    have b3 := mul_le_mul_of_nonneg_left b2 (by positivity : 0 ≤ (1.415 * Y) ^ 2)
    nlinarith [sq_nonneg Y]
  rw [a2]
  calc _ ≤ 2 * (10 + 80 * 1.415 + 80 * (1 / 400) + 240 * (1 / 400) : ℝ) := mul_le_mul a1 (by linarith) (by positivity) (by norm_num)
    _ ≤ 282 := by norm_num
end WheelBoth

end Gait
end Bamdp

#print axioms Bamdp.Gait.comes_to
#print axioms Bamdp.Gait.no_more
#print axioms Bamdp.Gait.pair_one
#print axioms Bamdp.Gait.floor
#print axioms Bamdp.Gait.floor_log
#print axioms Bamdp.Gait.floor_root
#print axioms Bamdp.Gait.swing_goes
#print axioms Bamdp.Gait.seeks_loss
#print axioms Bamdp.Gait.seeks_most
#print axioms Bamdp.Gait.floor_short
#print axioms Bamdp.Gait.told_near
#print axioms Bamdp.Gait.ratio_gait
#print axioms Bamdp.Gait.ratio_short
#print axioms Bamdp.Gait.wheel_still
#print axioms Bamdp.Gait.listens_most
#print axioms Bamdp.Gait.floor_until
#print axioms Bamdp.Gait.floor_long
#print axioms Bamdp.Gait.wheel_log
#print axioms Bamdp.Gait.wheel_ratio
