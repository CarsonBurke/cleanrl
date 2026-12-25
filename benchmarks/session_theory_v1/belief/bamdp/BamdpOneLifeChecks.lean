import BamdpOneLife

/-! Pathwise facts about `one_life`: what its hypotheses already say, and what it needs of the pay. -/

open Finset Matrix
open Bamdp.Gaussian Bamdp.LifeList Bamdp.Practice Bamdp.Practice.Course Bamdp.Practice.Begin
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp.OneLife

section Pay
variable {v : ℕ → ℝ} {N : ℕ} {α C κ η : ℝ} {y z : ℕ → ℝ} {act : ℕ → Book → Do}

/-- `covered` for pay that may be negative, but never below `-η`. An episode away is paid for before it is lived, so only the last one can be short. -/
lemma covered_neg (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hη : 0 ≤ η) (hy : ∀ x < N, -η ≤ y x) (hz : ∀ t, -η ≤ z t) (ha : ∀ t s, act t s ≠ .earn → Affords v N α C s) : ∀ t ≤ N,
    ((live v κ y z act t).seen + (live v κ y z act t).used) * reach v N (live v κ y z act t).own ≤
      C + (1 + α) * η + (live v κ y z act t).paid + α * ((live v κ y z act t).got + v ((live v κ y z act t).own + 1) * (N - t : ℕ))
  | 0, _ => by
    have := mul_nonneg hα (mul_nonneg (sure_nonneg hv h0 1) (Nat.cast_nonneg N : (0 : ℝ) ≤ N))
    have := mul_nonneg (by linarith : 0 ≤ 1 + α) hη
    simp only [live, Nat.sub_zero, Nat.cast_zero, zero_add, zero_mul, add_zero]; linarith
  | t + 1, ht => by
    have ih := covered_neg hv h0 hα hC hη hy hz ha t (by omega)
    have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := act) t
    have hA := ha t (live v κ y z act t)
    rw [live]
    set s := live v κ y z act t
    have hr : ((N - t : ℕ) : ℝ) = (N - (t + 1) : ℕ) + 1 := by exact_mod_cast (by omega : N - t = N - (t + 1) + 1)
    have hr0 : (0 : ℝ) ≤ (N - (t + 1) : ℕ) := Nat.cast_nonneg _
    cases h : act t s with
    | earn =>
      simp only [step]
      have h1 : ((s.seen : ℝ) + s.used) * reach v N (s.own + 1) ≤ (s.seen + s.used) * reach v N s.own := by
        by_cases h2 : s.seen + s.used = 0
        · rw [show (s.seen : ℝ) + s.used = 0 by exact_mod_cast h2]; simp
        · exact mul_le_mul_of_nonneg_left (reach_down hv (by simp only [Book.clock] at hc; omega)) (by positivity)
      have h2 := mul_le_mul_of_nonneg_right (hv.1 (s.own + 1).le_succ) hr0
      have h3 : s.got + v (s.own + 1) * (N - t : ℕ) ≤ s.got + v (s.own + 1) + v (s.own + 1 + 1) * (N - (t + 1) : ℕ) := by rw [hr, Nat.succ_eq_add_one] at *; linarith
      have h4 := mul_le_mul_of_nonneg_left h3 hα
      linarith
    | use =>
      have h1 := hA (by rw [h]; simp)
      rw [Affords, hc] at h1
      have h2 := mul_le_mul_of_nonneg_left (hz t) hα
      simp only [step]; push_cast
      linarith [hz t]
    | practise =>
      have h1 := hA (by rw [h]; simp)
      rw [Affords, hc] at h1
      have h3 := hy s.seen (by simp only [Book.clock] at hc; omega)
      have h2 := mul_le_mul_of_nonneg_left h3 hα
      simp only [step]; push_cast
      linarith

/-- **Safe with pay of either sign**, for one bad episode more. -/
theorem safe_neg (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hη : 0 ≤ η) (hy : ∀ x < N, -η ≤ y x) (hz : ∀ t, -η ≤ z t) (ha : ∀ t s, act t s ≠ .earn → Affords v N α C s) :
    ∑ k ∈ range N, v (k + 1) ≤ (1 + α) * (live v κ y z act N).got + C + (1 + α) * η := by
  have h1 := covered_neg (κ := κ) hv h0 hα hC hη hy hz ha N le_rfl
  have hc := live_clock (v := v) (κ := κ) (y := y) (z := z) (act := act) N
  have hg := live_got (v := v) (κ := κ) (y := y) (z := z) (act := act) N
  set s := live v κ y z act N
  have ho : s.own ≤ N := by simp only [Book.clock] at hc; omega
  have h2 : ∑ k ∈ Ico s.own N, v (k + 1) ≤ (N - s.own : ℕ) * reach v N s.own := by
    rw [← Nat.card_Ico, ← nsmul_eq_mul]
    exact sum_le_card_nsmul _ _ _ fun k hk => reach_le hv (mem_Ico.1 hk).1 (mem_Ico.1 hk).2
  have h3 : ((N - s.own : ℕ) : ℝ) = s.seen + s.used := by
    simp only [Book.clock] at hc; exact_mod_cast (by omega : N - s.own = s.seen + s.used)
  rw [← sum_range_add_sum_Ico _ ho]
  rw [h3] at h2
  simp only [Nat.sub_self, Nat.cast_zero, mul_zero, add_zero] at h1
  linarith

/-- **The memory is never stopped, whatever the sign of the pay.** Pay may exceed `p` by the margin `κ` by which finds are credited less, and may be negative, as long as exploring as a whole never lost more than `C + α` times what was earned covers. -/
theorem stays_noise (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) {n0 : ℕ} (hn : Begins v N α C n0) {A : ℕ → ℝ} {L p : ℝ} (hp : reach v N n0 ≤ p) (hyp : ∀ x < N - n0, y x ≤ p + κ)
    (low : ∀ x < N - n0, 0 ≤ C + (1 + α) * ∑ i ∈ range x, y i + α * ∑ k ∈ range n0, v (k + 1)) (behind : ∀ x ≤ N - n0, A x - L ≤ ∑ i ∈ range x, y i) (afford : Covers v N α C n0 A L p) :
    (life v N α C κ y z N).got = ∑ k ∈ range n0, v (k + 1) + ∑ i ∈ range (N - n0), y i ∧ (life v N α C κ y z N).seen = N - n0 := by
  have hp0 : 0 ≤ p := (reach_nonneg hv h0 _).trans hp
  have hvp : v (n0 + 1) ≤ p := (reach_self hv _).trans hp
  have key : ∀ x ≤ N - n0, ∃ R, 0 ≤ R ∧ R ≤ p ∧ life v N α C κ y z (n0 + x) = ⟨n0, 0, x, ∑ i ∈ range x, y i, ∑ i ∈ range x, y i, ∑ k ∈ range n0, v (k + 1) + ∑ i ∈ range x, y i, R⟩ := by
    intro x
    induction x with
    | zero => intro _; exact ⟨0, le_rfl, hp0, by rw [add_zero, earns_first hv h0 hα hC hn n0 le_rfl]; simp [earning]⟩
    | succ x ih =>
      intro hx
      obtain ⟨R, hR0, hRp, hs⟩ := ih (by omega)
      have h1 := behind x (by omega)
      have h2 := afford x (by omega)
      have hD := low x (by omega)
      set D := ∑ i ∈ range x, y i
      set E := ∑ k ∈ range n0, v (k + 1)
      have hroom : Room v N α C ⟨n0, 0, x, D, D, E + D, R⟩ := by
        unfold Room
        rw [show Book.clock ⟨n0, 0, x, D, D, E + D, R⟩ + 2 = n0 + x + 2 by simp only [Book.clock]; omega]
        simp only [Nat.cast_zero, add_zero]
        set r : ℝ := ((N - (n0 + x + 2) : ℕ) : ℝ)
        have hr : 0 ≤ r := Nat.cast_nonneg _
        have h3 := mul_le_mul_of_nonneg_left h1 (by linarith : 0 ≤ 1 + α)
        constructor
        · have := mul_le_mul_of_nonneg_left hp (by positivity : (0 : ℝ) ≤ x + 2); linarith
        · rcases le_total ((x : ℝ) + 2) (α * r) with h4 | h4
          · have := mul_le_mul_of_nonneg_right h4 hR0; linarith
          · have h5 := mul_le_mul_of_nonneg_left hRp (sub_nonneg.2 h4)
            have h6 := mul_le_mul_of_nonneg_left hvp (mul_nonneg hα hr)
            linarith
      refine ⟨max R (y x - κ), hR0.trans (le_max_left _ _), max_le hRp (by linarith [hyp x (by omega)]), ?_⟩
      have hru : rule v N α C ⟨n0, 0, x, D, D, E + D, R⟩ = .practise := ite_eq_left hroom
      rw [life] at hs ⊢
      rw [← add_assoc, live, hs, hru]; simp only [step, sum_range_succ, add_assoc]; rfl
  obtain ⟨R, -, -, h⟩ := key (N - n0) le_rfl
  rw [Nat.add_sub_cancel' hn.1.le] at h
  rw [h]; exact ⟨rfl, rfl⟩

/-- **`Covers` compares with every agent.** Where the allowance covers what is open, the life makes, up to `1 + α`, more than `p` in every episode but `n0` of them, and no agent, told the world or not, makes more than `p` per episode.
So the memory's want must itself pay about `p / (1 + α)`, and within that factor nothing is assumed about lots of wants. -/
theorem covers_near_all (hv : v ∈ Slowing) (h0 : 0 ≤ v 0) (hα : 0 ≤ α) (hC : 0 ≤ C) (hκ : 0 ≤ κ) (hy : ∀ x, 0 ≤ y x) {n0 : ℕ} (hn : Begins v N α C n0) {A : ℕ → ℝ} {L p : ℝ} (hp : reach v N n0 ≤ p) (hyp : ∀ x < N - n0, y x ≤ p)
    (behind : ∀ x ≤ N - n0, A x - L ≤ ∑ i ∈ range x, y i) (afford : Covers v N α C n0 A L p) : N * p ≤ (1 + α) * (life v N α C κ y z N).got + C + n0 * p := by
  obtain ⟨h1, -⟩ := stays (z := z) hv h0 hα hC hκ hy hn hp hyp behind afford
  obtain ⟨H, hH⟩ : ∃ H, N - n0 = H + 1 := ⟨N - n0 - 1, by have := hn.1; omega⟩
  have h2 := afford H (by omega)
  have h3 := behind H (by omega)
  rw [show N - (n0 + H + 2) = 0 by omega, Nat.cast_zero, mul_zero, add_zero] at h2
  rw [h1, hH, sum_range_succ]
  have hE : 0 ≤ ∑ k ∈ range n0, v (k + 1) := sum_nonneg fun k _ => sure_nonneg hv h0 _
  have h4 := mul_le_mul_of_nonneg_left h3 (by linarith : 0 ≤ 1 + α)
  have h5 := mul_nonneg (by linarith : 0 ≤ 1 + α) (hy H)
  have h6 : (N : ℝ) = n0 + (H + 1) := by exact_mod_cast (by omega : N = n0 + (H + 1))
  have h7 : 0 ≤ p := (reach_nonneg hv h0 _).trans hp
  rw [h6]; linarith

/-- A find can be had again when using it never pays less than what finds are credited with: the margin `κ` must cover the noise of the pay that made the find and of the pay that uses it. -/
theorem again_of_margin (hz : ∀ t, 0 ≤ z t) (h : ∀ t < N, ∀ j < (life v N α C κ y z t).seen, y j - κ ≤ z t) : Again v N α C κ y z := by
  have key : ∀ (t : ℕ) (r : ℝ), 0 ≤ r → (∀ j < (life v N α C κ y z t).seen, y j - κ ≤ r) → (life v N α C κ y z t).ref ≤ r := by
    intro t
    induction t with
    | zero => intro r hr _; exact hr
    | succ t ih =>
      intro r hr hj
      simp only [life, live] at hj ⊢
      simp only [life] at ih
      cases hru : rule v N α C (live v κ y z (fun _ => rule v N α C) t) <;> rw [hru] at hj <;> simp only [step] at hj ⊢
      · exact ih r hr hj
      · exact (min_le_left _ _).trans (ih r hr hj)
      · exact max_le (ih r hr fun j h => hj j (by omega)) (hj _ (by omega))
  exact fun t ht _ => key t _ (hz t) (h t ht)
end Pay

section Memory
variable {k W : Type*} [Fintype k] [DecidableEq k] {s ℓ β c ζ : ℝ} {P0 : Matrix k k ℝ} {θ : k → ℝ} {H : ℕ} {ψ : ℕ → W → k → ℝ} {φ : ℕ → k → ℝ} {V : ℕ → W → ℝ} {w : ℕ → W} {fl : ℕ → Prop}

/-- **`D = H c` says nothing.** Any course of wants whatsoever, with no memory, loses at most `c` per episode, by `wait` alone. So `Right` with `D = H c`, as in `right_exists`, bounds the loss by more than anyone can lose. -/
theorem any_course {a : W} (close : ∀ t a, V t a ≤ ψ t a ⬝ᵥ θ + ζ) (last : ∀ a, ψ H a = 0) (wait : ∀ t, V t a - V (t + 1) a ≤ (ψ t (w t) - ψ (t + 1) (w t)) ⬝ᵥ θ + c) (stay : ∀ t, stray fl ψ φ w t = 0) :
    V 0 a ≤ ∑ t ∈ range H, base fl φ t ⬝ᵥ θ + H * c + ζ := by
  have key : ∀ n, V 0 a - V n a ≤ ∑ t ∈ range n, base fl φ t ⬝ᵥ θ + n * c := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      have h1 := wait n
      have h2 : ψ n (w n) - ψ (n + 1) (w n) = base fl φ n := sub_eq_zero.1 (stay n)
      rw [h2] at h1
      rw [sum_range_succ]; push_cast; linarith
  have h := close H a
  rw [last, zero_dotProduct] at h
  linarith [key H]
end Memory

/-! ### One rule for all worlds -/
section Learner
variable {k W : Type*} [Fintype k] [DecidableEq k] (s ℓ β : ℝ) (P0 : Matrix k k ℝ) (S0 : k → ℝ) (ψ g : List W → W → k → ℝ)

/-- Features of episode `t` of a list of episodes, newest first. `g l a`: features of one episode of `a` after the wants `l`. -/
def shown : List (W × ℝ) → ℕ → k → ℝ
  | [], _ => 0
  | e :: l, t => if t = l.length then g (l.map Prod.fst) e.1 else shown l t

/-- Pay of episode `t` of the list. -/
def heard : List (W × ℝ) → ℕ → ℝ
  | [], _ => 0
  | e :: l, t => if t = l.length then e.2 else heard l t

/-- What the memory claims for each want, from the list alone. `ψ l a`: features of the pay to come of `a` after the wants `l`. -/
noncomputable def view (l : List (W × ℝ)) (a : W) : ℝ :=
  claim β (cov s P0 (shown g l)) (center s P0 S0 (shown g l) (heard l)) (fun _ => ψ (l.map Prod.fst)) (fresh s ℓ P0 (shown g l) l.length) l.length a

/-- **The memory's rule as a function of what was explored and paid**, and of nothing else: not of the world. -/
noncomputable def learner [Nonempty W] (l : List (W × ℝ)) : W := top (view s ℓ β P0 S0 ψ g l)

variable {s ℓ β P0 S0 ψ g} (b K : ℕ) (skill : ℕ → W) (pick : List (W × ℝ) → W) (pay : List W → W → ℝ)

/-- The wants explored in the first `t` explored episodes. -/
noncomputable def hist (t : ℕ) : List W := (tale b K skill pick pay t).map Prod.fst

/-- The want explored in episode `t`. -/
noncomputable def did (t : ℕ) : W := choice b K skill pick t (tale b K skill pick pay t)

variable {b K skill pick pay}

lemma hist_length (t : ℕ) : (hist b K skill pick pay t).length = t := by rw [hist, List.length_map, tale_length]

lemma shown_tale : ∀ x t, t < x → shown g (tale b K skill pick pay x) t = g (hist b K skill pick pay t) (did b K skill pick pay t)
  | 0, _, h => absurd h (Nat.not_lt_zero _)
  | x + 1, t, h => by
    rw [tale, shown, tale_length]
    split_ifs with e
    · rw [e]; rfl
    · exact shown_tale x t (by omega)

lemma heard_tale : ∀ x t, t < x → heard (tale b K skill pick pay x) t = came b K skill pick pay t
  | 0, _, h => absurd h (Nat.not_lt_zero _)
  | x + 1, t, h => by
    rw [tale, heard, tale_length]
    split_ifs with e
    · rw [e]; rfl
    · exact heard_tale x t (by omega)

/-- What the learner claims along its life is what the memory of `one_life` claims. -/
lemma view_tale (hs : 0 < s) (hP : P0.PosDef) (t : ℕ) (a : W) : view s ℓ β P0 S0 ψ g (tale b K skill pick pay t) a =
    claim β (cov s P0 fun t => g (hist b K skill pick pay t) (did b K skill pick pay t)) (center s P0 S0 (fun t => g (hist b K skill pick pay t) (did b K skill pick pay t)) (came b K skill pick pay)) (fun t => ψ (hist b K skill pick pay t))
      (fresh s ℓ P0 (fun t => g (hist b K skill pick pay t) (did b K skill pick pay t)) t) t a := by
  have h1 := shown_tale (b := b) (K := K) (skill := skill) (pick := pick) (pay := pay) (g := g) t
  have h2 := heard_tale (b := b) (K := K) (skill := skill) (pick := pick) (pay := pay) t
  have hf := fresh_le (ℓ := ℓ) (φ := fun t => g (hist b K skill pick pay t) (did b K skill pick pay t)) hs hP t
  simp only [view, claim, tale_length]
  rw [fresh_congr hs hP h1, cov_congr fun u hu => h1 u (hu.trans_le hf), center_congr (fun u hu => h1 u (hu.trans_le hf)) fun u hu => h2 u (hu.trans_le hf)]
  rfl

/-- The learner follows the largest claim, in every world. -/
lemma learner_picks [Finite W] [Nonempty W] (hs : 0 < s) (hP : P0.PosDef) (hpick : pick = learner s ℓ β P0 S0 ψ g) (t : ℕ) (a : W) :
    claim β (cov s P0 fun t => g (hist b K skill pick pay t) (did b K skill pick pay t)) (center s P0 S0 (fun t => g (hist b K skill pick pay t) (did b K skill pick pay t)) (came b K skill pick pay)) (fun t => ψ (hist b K skill pick pay t))
      (fresh s ℓ P0 (fun t => g (hist b K skill pick pay t) (did b K skill pick pay t)) t) t a ≤
    claim β (cov s P0 fun t => g (hist b K skill pick pay t) (did b K skill pick pay t)) (center s P0 S0 (fun t => g (hist b K skill pick pay t) (did b K skill pick pay t)) (came b K skill pick pay)) (fun t => ψ (hist b K skill pick pay t))
      (fresh s ℓ P0 (fun t => g (hist b K skill pick pay t) (did b K skill pick pay t)) t) t (wants b K skill pick pay t) := by
  rw [← view_tale hs hP, ← view_tale hs hP]
  have h : wants b K skill pick pay t = top (view s ℓ β P0 S0 ψ g (tale b K skill pick pay t)) := by rw [wants, hpick]; rfl
  rw [h]; exact top_spec _ _

lemma did_memory {t : ℕ} (h : ¬ onFloor b t) : did b K skill pick pay t = wants b K skill pick pay t := by
  have h' : ¬ (t + 1) % b = 0 := h
  rw [did, choice, ite_eq_right h', wants]

/-- `Still` for the learner, whatever the pay is, noise included, when the estimate is sound and the noise bounded. -/
theorem learner_still [Finite W] [Nonempty W] {q : W → k → ℝ} {X Λ Z : ℝ} (hs : 0 < s) (hP : P0.PosDef) (hpick : pick = learner s ℓ β P0 S0 (fun _ => q) fun _ => q) (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ)
    (sure : Sure β (cov s P0 fun t => q (did b K skill pick pay t)) (center s P0 S0 (fun t => q (did b K skill pick pay t)) (came b K skill pick pay)) θ H)
    (noise : ∀ x ≤ H, ∑ t ∈ range x, (base (onFloor b) (fun t => q (did b K skill pick pay t)) t ⬝ᵥ θ - came b K skill pick pay t) ≤ Z) :
    Still s ℓ β X Λ Z P0 θ H q (fun t => q (did b K skill pick pay t)) (wants b K skill pick pay) (center s P0 S0 (fun t => q (did b K skill pick pay t)) (came b K skill pick pay)) (came b K skill pick pay) (onFloor b) :=
  ⟨fun t _ _ a => learner_picks (ψ := fun _ => q) (g := fun _ => q) hs hP hpick t a, fun t _ h => by rw [did_memory h], sure, fun _ => hX _, fun _ => hL _, noise⟩

/-- **One rule for all worlds**: `still_exists` with `pick` before `θ`. -/
theorem one_rule_still [Finite W] [Nonempty W] {X Λ : ℝ} (hs : 0 < s) (hP : P0.PosDef) (q : W → k → ℝ) (hX : ∀ a, q a ⬝ᵥ P0 *ᵥ q a ≤ X) (hL : ∀ a, q a ⬝ᵥ q a ≤ Λ) (β : ℝ) :
    ∃ pick : List (W × ℝ) → W, ∀ θ : k → ℝ, √(Belief.energy P0 S0 θ) ≤ β → (∀ a, 0 ≤ q a ⬝ᵥ θ) → ∀ H, ∃ (φ : ℕ → k → ℝ) (S : ℕ → k → ℝ),
      Still s ℓ β X Λ 0 P0 θ H q φ (wants b K skill pick fun _ a => q a ⬝ᵥ θ) S (came b K skill pick fun _ a => q a ⬝ᵥ θ) (onFloor b) := by
  refine ⟨learner s ℓ β P0 S0 (fun _ => q) fun _ => q, fun θ hβ hg H => ⟨_, _, learner_still (θ := θ) hs hP rfl hX hL ?_ fun x _ => sum_nonpos fun t _ => ?_⟩⟩
  · intro n hn x
    exact (sure_exact (S0 := S0) (θ := θ) hs hP _ H n hn x).trans (mul_le_mul_of_nonneg_right hβ (width_nonneg _ _))
  · rw [sub_nonpos]; unfold base; split_ifs
    · rw [zero_dotProduct]; exact hg _
    · exact le_rfl
/-! Wants moved by practice, by whomever, with a floor whose schedule is foreseen. -/

variable {Z' : Type*} (mv : ℕ → Z' → W → Z') (f : ℕ → Z' → W → k → ℝ) (z0 : Z')

/-- The state after the wants of a list were practised, newest first. -/
def after' : List W → Z'
  | [] => z0
  | a :: l => mv l.length (after' l) a

/-- Features of the pay to come of `a` over the memory's episodes among the next `r`, if `a` gets them all. The floor practises on schedule, which moves the state and is not counted. -/
noncomputable def planned (b K : ℕ) (skill : ℕ → W) : ℕ → ℕ → Z' → W → k → ℝ
  | 0, _, _, _ => 0
  | r + 1, t, x, a => if (t + 1) % b = 0 then planned b K skill r (t + 1) (mv t x (skill (t / b % K))) a else f t x a + planned b K skill r (t + 1) (mv t x a) a

variable {mv f z0}

/-- **`Right` for growing wants**, any state that practice moves, the floor's practice included, with noise in the pay: nothing moves unforeseen (`J = 0`). `hc`: an episode of `a'` delays `a` by at most `c`. -/
theorem learner_right [Finite W] [Nonempty W] {X Λ Z D c : ℝ} (hs : 0 < s) (hP : P0.PosDef) {a : W}
    (hpick : pick = learner s ℓ β P0 S0 (fun l => planned mv f b K skill (H - l.length) l.length (after' mv z0 l)) fun l => f l.length (after' mv z0 l)) (hX : ∀ t x a, f t x a ⬝ᵥ P0 *ᵥ f t x a ≤ X) (hL : ∀ t x a, f t x a ⬝ᵥ f t x a ≤ Λ)
    (hc0 : 0 ≤ c) (hc : ∀ t < H, ¬ onFloor b t → ∀ x a a', planned mv f b K skill (H - t) t x a ⬝ᵥ θ - planned mv f b K skill (H - (t + 1)) (t + 1) (mv t x a') a ⬝ᵥ θ ≤ f t x a' ⬝ᵥ θ + c) (hD : 0 ≤ D) :
    let φ : ℕ → k → ℝ := fun t => f (hist b K skill pick pay t).length (after' mv z0 (hist b K skill pick pay t)) (did b K skill pick pay t)
    let S := center s P0 S0 φ (came b K skill pick pay)
    let ψ : ℕ → W → k → ℝ := fun t => planned mv f b K skill (H - (hist b K skill pick pay t).length) (hist b K skill pick pay t).length (after' mv z0 (hist b K skill pick pay t))
    let V : ℕ → W → ℝ := fun t a => ψ t a ⬝ᵥ θ
    Sure β (cov s P0 φ) S θ H → (∀ x ≤ H, ∑ t ∈ range x, (base (onFloor b) φ t ⬝ᵥ θ - came b K skill pick pay t) ≤ Z) → (∀ t < H, owed s ℓ β c 0 P0 ψ φ V (wants b K skill pick pay) S a t ≤ D) →
      Right s ℓ β c 0 X Λ D 0 Z P0 θ H ψ φ V (wants b K skill pick pay) S (came b K skill pick pay) (onFloor b) a := by
  intro φ S ψ V sure noise promise
  have hh : ∀ t, hist b K skill pick pay (t + 1) = did b K skill pick pay t :: hist b K skill pick pay t := fun t => rfl
  have hψ : ∀ t a, ψ t a = planned mv f b K skill (H - t) t (after' mv z0 (hist b K skill pick pay t)) a := fun t a => by simp only [ψ, hist_length]
  have hψ1 : ∀ t a, ψ (t + 1) a = planned mv f b K skill (H - (t + 1)) (t + 1) (mv t (after' mv z0 (hist b K skill pick pay t)) (did b K skill pick pay t)) a := fun t a => by rw [hψ, hh, after', hist_length]
  have hφ : ∀ t, φ t = f t (after' mv z0 (hist b K skill pick pay t)) (did b K skill pick pay t) := fun t => by simp only [φ, hist_length]
  have hfl : ∀ t, onFloor b t → did b K skill pick pay t = skill (t / b % K) := fun t h => by
    have h' : (t + 1) % b = 0 := h
    rw [did, choice, ite_eq_left h']
  -- in an episode of the floor nothing changes for any want
  have quiet : ∀ t < H, onFloor b t → ∀ a, ψ t a = ψ (t + 1) a := fun t ht h a => by
    have h' : (t + 1) % b = 0 := h
    rw [hψ, hψ1, hfl t h, show H - t = (H - (t + 1)) + 1 by omega, planned, ite_eq_left h']
  have still : ∀ t < H, stray (onFloor b) ψ φ (wants b K skill pick pay) t = 0 := fun t ht => by
    by_cases h : onFloor b t
    · rw [stray, base, ite_eq_left h, quiet t ht h, sub_self, sub_zero]
    · have h' : ¬ (t + 1) % b = 0 := h
      rw [stray, base, ite_eq_right h, hψ, hψ1, hφ, did_memory h, show H - t = (H - (t + 1)) + 1 by omega, planned, ite_eq_right h']; abel
  refine ⟨⟨fun t a => learner_picks (ψ := fun l => planned mv f b K skill (H - l.length) l.length (after' mv z0 l)) (g := fun l => f l.length (after' mv z0 l)) hs hP hpick t a, fun t a => (add_zero _).ge, fun t a => ?_, fun a => ?_⟩, sure, fun t => hX _ _ _, fun t => hL _ _ _, hD, promise, fun x hx => ?_, noise⟩
  · by_cases ht : t < H
    · by_cases h : onFloor b t
      · simp only [V]; rw [quiet t ht h a, quiet t ht h (wants b K skill pick pay t)]; simp only [sub_self, zero_dotProduct, zero_add]; exact hc0
      · have h1 : ψ t (wants b K skill pick pay t) - ψ (t + 1) (wants b K skill pick pay t) = φ t := by
          have := still t ht
          rw [stray, base, ite_eq_right h] at this; exact sub_eq_zero.1 this
        rw [h1]; simp only [V]; rw [hψ, hψ1, hφ]; exact hc t ht h _ _ _
    · simp only [V, hψ, show H - t = 0 by omega, show H - (t + 1) = 0 by omega, planned, sub_self, zero_dotProduct, zero_add]; exact hc0
  · rw [hψ, Nat.sub_self, planned]
  · refine sum_nonpos fun t ht => ?_
    rw [still t ((mem_range.1 ht).trans_le hx)]
    simp [LifeList.width]
end Learner
end Bamdp.OneLife

#print axioms Bamdp.OneLife.safe_neg
#print axioms Bamdp.OneLife.stays_noise
#print axioms Bamdp.OneLife.covers_near_all
#print axioms Bamdp.OneLife.again_of_margin
#print axioms Bamdp.OneLife.any_course
#print axioms Bamdp.OneLife.learner_still
#print axioms Bamdp.OneLife.one_rule_still
#print axioms Bamdp.OneLife.learner_right
