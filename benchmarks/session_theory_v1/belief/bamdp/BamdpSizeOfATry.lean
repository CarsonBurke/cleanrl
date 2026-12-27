import BamdpExactBody

/-!
# How big a try should be, from noise, doubt and turns left

The body and the sum of `BamdpExactBody`, now with noise `v > 0`. There `V` was a ceiling. Here is a floor, reached by a
way of acting that looks for `r` turns, one least known way a turn, and then does what the weights say.

* `looks`: what any `r` looks fixed beforehand and `m` turns of use bring, exactly: use is worth what the weights
  forecast and half `S = Σ_{i<m} |b i|²` times the doubt the looks took.
* `best_size`: a look of size `ε` along a way with doubt `l` takes `l² ε² / (v + l ε²)` of it and costs `ε² / 2`.
  With `ε² = √(S v) - v / l` it brings `(l √S - √v)² / (2 l)`; if `S l² ≤ v` the way is not worth a try and `ε = 0`.
  So AMONG LOOKS FIXED BEFOREHAND, size and threshold come from the one sum. The best way of acting tries sooner, as later use
  teaches too (`v = 10`, `l = 1`, 9 turns: `S = 8`, yet the best first act is .62).
* `floor`: from any weights and sureness the best is at least what use alone forecasts over the last `m` turns plus those gains.
* `floor_fresh`: where `M * P = 0` the looks can be laid on top of use, and the looking turns' use is not lost.

The bound is the reviewer's.

Limits. As in `BamdpExactBody`: `W` meets the act only and pay is linear in the place. Looks are fixed beforehand and what is learnt
while looking is not used until they end, nor what use teaches after: so the floor doesn't reach `V` as `v` goes to nought.
`v` must be true chance, fresh each time. Misfit of the keys is not.
-/

namespace BamdpSizeOfATry

open Finset Matrix MeasureTheory BamdpWorthOfLearning BamdpExactBody

variable {k d : Type*} [Fintype k] [DecidableEq k] [Fintype d] [DecidableEq d]

/-! ### Means -/

/-- `F` has the mean `a`. -/
def Mean (μ : Measure (d → ℝ)) (F : (d → ℝ) → ℝ) (a : ℝ) : Prop := Integrable F μ ∧ ∫ z, F z ∂μ = a

variable {μ : Measure (d → ℝ)} {F G : (d → ℝ) → ℝ} {p q : ℝ}

omit [Fintype d] [DecidableEq d] in
lemma Mean.add (f : Mean μ F p) (g : Mean μ G q) : Mean μ (fun z => F z + G z) (p + q) :=
  ⟨f.1.add g.1, by rw [integral_add f.1 g.1, f.2, g.2]⟩

omit [Fintype d] [DecidableEq d] in
lemma Mean.mul (f : Mean μ F p) (r : ℝ) : Mean μ (fun z => r * F z) (r * p) :=
  ⟨f.1.const_mul r, by rw [integral_const_mul, f.2]⟩

omit [Fintype d] [DecidableEq d] in
lemma Mean.sum {F : ℕ → (d → ℝ) → ℝ} {p : ℕ → ℝ} (n : ℕ) (f : ∀ i, Mean μ (F i) (p i)) :
    Mean μ (fun z => ∑ i ∈ range n, F i z) (∑ i ∈ range n, p i) :=
  ⟨integrable_finsetSum _ fun i _ => (f i).1, by
    rw [integral_finsetSum _ fun i _ => (f i).1]; exact sum_congr rfl fun i _ => (f i).2⟩

omit [Fintype d] in
lemma const (h : Fresh μ) (r : ℝ) : Mean μ (fun _ => r) r := by
  have := h.prob; exact ⟨integrable_const _, by simp⟩

omit [DecidableEq k] in
/-- What is linear in the readout keeps its mean. -/
lemma lin (h : Fresh μ) (g : d → ℝ) (M : Matrix d k ℝ) (u w : k → ℝ) :
    Mean μ (fun z => (g ᵥ* (M + vecMulVec z u)) ⬝ᵥ w) ((g ᵥ* M) ⬝ᵥ w) := by
  have := (const h ((g ᵥ* M) ⬝ᵥ w)).add (Mean.mul ⟨h.int_dot g, h.dot g⟩ (u ⬝ᵥ w))
  rw [mul_zero, add_zero] at this
  convert this using 2 with z
  rw [vecMul_add, vecMul_vecMulVec, add_dotProduct, smul_dotProduct, smul_eq_mul, mul_comm]

omit [DecidableEq k] in
/-- Its square grows by what was learnt. -/
lemma quad (h : Fresh μ) (g : d → ℝ) (M : Matrix d k ℝ) (u : k → ℝ) :
    Mean μ (fun z => (g ᵥ* (M + vecMulVec z u)) ⬝ᵥ (g ᵥ* (M + vecMulVec z u)))
      ((g ᵥ* M) ⬝ᵥ (g ᵥ* M) + (g ⬝ᵥ g) * (u ⬝ᵥ u)) := by
  have := ((const h ((g ᵥ* M) ⬝ᵥ (g ᵥ* M))).add (Mean.mul ⟨h.int_dot g, h.dot g⟩ (2 * ((g ᵥ* M) ⬝ᵥ u)))).add
    (Mean.mul ⟨h.int_sq g, h.sq g⟩ (u ⬝ᵥ u))
  convert this using 1
  · funext z; rw [write_sq]
  · ring

lemma place (h : Fresh μ) (g y : d → ℝ) (s : ℝ) : Mean μ (fun z => g ⬝ᵥ (y + s • z)) (g ⬝ᵥ y) := by
  have := (const h (g ⬝ᵥ y)).add (Mean.mul ⟨h.int_dot g, h.dot g⟩ s)
  rw [mul_zero, add_zero] at this
  convert this using 2 with z
  rw [dotProduct_add, dotProduct_smul, smul_eq_mul]

/-! ### Look, then use -/

variable (v : ℝ) (A : ℕ → Matrix d d ℝ) (c : ℕ → d → ℝ) (M₀ : Matrix d k ℝ) (P₀ : Matrix k k ℝ)
  (g : ℕ → k → ℝ) (r : ℕ)

/-- What look `t` teaches, nothing once the looks are over. -/
noncomputable def lesson (t : ℕ) : k → ℝ := if t < r then told v (unsure v P₀ g t) (g t) else 0

/-- The weights as the looks left them. -/
noncomputable def held : List (d → ℝ) → Matrix d k ℝ
  | [] => M₀
  | z :: h => held h + vecMulVec z (lesson v P₀ g r h.length)

/-- `r` looks fixed beforehand, then what those weights say is best. -/
noncomputable def lookUse : Way d k := fun n h _ _ _ =>
  if h.length < r then g h.length else b A c n ᵥ* held v M₀ P₀ g r h

variable {v A c M₀ P₀ g r}

omit [DecidableEq k] in
/-- One turn of the sum, once the mean of what follows is had. -/
lemma one_turn {π : Way d k} {n : ℕ} {h : List (d → ℝ)} {x : d → ℝ} {M : Matrix d k ℝ} {P : Matrix k k ℝ}
    {a : k → ℝ} (ha : π n h x M P = a) {K : (d → ℝ) → ℝ} {q : ℝ}
    (hs : ∀ z, Sound μ v A c π n (z :: h) (aim A n x M a + √(width v P a) • z) (M + vecMulVec z (told v P a)) (left v P a)
      ∧ J μ v A c π n (z :: h) (aim A n x M a + √(width v P a) • z) (M + vecMulVec z (told v P a)) (left v P a)
        = B A c n ⬝ᵥ (aim A n x M a + √(width v P a) • z) + K z)
    (hF : Fresh μ) (hK : Mean μ K q) :
    Sound μ v A c π (n + 1) h x M P ∧ J μ v A c π (n + 1) h x M P
      = B A c (n + 1) ⬝ᵥ x + ((b A c n ᵥ* M) ⬝ᵥ a - a ⬝ᵥ a / 2 + q) := by
  have m := (place hF (B A c n) (aim A n x M a) (√(width v P a))).add hK
  have t := turn (A := A) (c := c) n x M a
  refine ⟨⟨?_, fun z => ?_⟩, ?_⟩
  · simp only [ha, fun z => (hs z).2]; exact m.1
  · simp only [ha]; exact (hs z).1
  · rw [J]; simp only [ha, fun z => (hs z).2]; rw [m.2]; linarith

omit [DecidableEq k] in
/-- Use brings what the weights forecast. -/
lemma use (hF : Fresh μ) : ∀ (n : ℕ) (h : List (d → ℝ)) (x : d → ℝ) (M : Matrix d k ℝ) (P : Matrix k k ℝ),
    r ≤ h.length → Sound μ v A c (lookUse v A c M₀ P₀ g r) n h x M P
      ∧ J μ v A c (lookUse v A c M₀ P₀ g r) n h x M P = B A c n ⬝ᵥ x + ∑ i ∈ range n,
        ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* held v M₀ P₀ g r h)
          + -((b A c i ᵥ* held v M₀ P₀ g r h) ⬝ᵥ (b A c i ᵥ* held v M₀ P₀ g r h) / 2)) := by
  intro n
  induction n with
  | zero => intro h x M P _; simp [Sound, J, B]
  | succ n ih =>
    intro h x M P hr
    set N := held v M₀ P₀ g r h with hN
    have ha : lookUse v A c M₀ P₀ g r n h x M P = b A c n ᵥ* N := by simp [lookUse, hr.not_gt, hN]
    have hh : ∀ z, held v M₀ P₀ g r (z :: h) = N := fun z => by simp [held, lesson, hr.not_gt, hN]
    have := one_turn ha (fun z => by
      have := ih (z :: h) (aim A n x M (b A c n ᵥ* N) + √(width v P (b A c n ᵥ* N)) • z)
        (M + vecMulVec z (told v P (b A c n ᵥ* N))) (left v P (b A c n ᵥ* N)) (by simp; omega)
      rwa [hh] at this) hF
      (Mean.sum n fun i => (lin hF (b A c i) M (told v P (b A c n ᵥ* N)) (b A c i ᵥ* N)).add (const hF _))
    refine ⟨this.1, this.2.trans ?_⟩
    rw [sum_range_succ]; ring_nf

omit [DecidableEq k] in
/-- The sum over the looks yet to come, by turns left. -/
lemma looks_from (hF : Fresh μ) (m : ℕ) : ∀ (q : ℕ) (h : List (d → ℝ)) (x : d → ℝ), h.length + q = r →
    Sound μ v A c (lookUse v A c M₀ P₀ g r) (m + q) h x (held v M₀ P₀ g r h) (unsure v P₀ g h.length)
      ∧ J μ v A c (lookUse v A c M₀ P₀ g r) (m + q) h x (held v M₀ P₀ g r h) (unsure v P₀ g h.length)
        = B A c (m + q) ⬝ᵥ x
          + (∑ j ∈ range q, ((b A c (m + j) ᵥ* held v M₀ P₀ g r h) ⬝ᵥ g (r - 1 - j) + -(g (r - 1 - j) ⬝ᵥ g (r - 1 - j) / 2))
          + ∑ i ∈ range m, 1 / 2 * ((b A c i ᵥ* held v M₀ P₀ g r h) ⬝ᵥ (b A c i ᵥ* held v M₀ P₀ g r h)
              + (b A c i ⬝ᵥ b A c i) * ∑ j ∈ range q, lesson v P₀ g r (r - 1 - j) ⬝ᵥ lesson v P₀ g r (r - 1 - j))) := by
  intro q
  induction q with
  | zero =>
    intro h x hr
    obtain ⟨s, e⟩ := use (μ := μ) (v := v) (A := A) (c := c) (M₀ := M₀) (P₀ := P₀) (g := g) (r := r) hF m h x
      (held v M₀ P₀ g r h) (unsure v P₀ g h.length) (by omega)
    refine ⟨s, e.trans ?_⟩
    simp only [range_zero, sum_empty, zero_add, mul_zero, add_zero]
    congr 1
    exact sum_congr rfl fun i _ => by ring_nf
  | succ q ih =>
    intro h x hr
    set M := held v M₀ P₀ g r h with hM
    set P := unsure v P₀ g h.length with hP
    have lt : h.length < r := by omega
    have now : r - 1 - q = h.length := by omega
    have ha : lookUse v A c M₀ P₀ g r (m + q) h x M P = g h.length := by simp [lookUse, lt]
    have hl : lesson v P₀ g r h.length = told v P (g h.length) := by simp [lesson, lt, hP]
    have := one_turn ha (fun z => by
      have := ih (z :: h) (aim A (m + q) x M (g h.length) + √(width v P (g h.length)) • z) (by simp; omega)
      have e1 : held v M₀ P₀ g r (z :: h) = M + vecMulVec z (told v P (g h.length)) := by rw [held, hl]
      have e2 : unsure v P₀ g (z :: h).length = left v P (g h.length) := by
        rw [List.length_cons, unsure]
      rwa [e1, e2] at this) hF
      ((Mean.sum q fun j => (lin hF (b A c (m + j)) M (told v P (g h.length)) (g (r - 1 - j))).add (const hF _)).add
        (Mean.sum m fun i => ((quad hF (b A c i) M (told v P (g h.length))).add (const hF _)).mul (1 / 2)))
    refine ⟨this.1, this.2.trans ?_⟩
    have fin : ∀ i, 1 / 2 * ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M)
          + (b A c i ⬝ᵥ b A c i) * (told v P (g h.length) ⬝ᵥ told v P (g h.length))
          + (b A c i ⬝ᵥ b A c i) * ∑ j ∈ range q, lesson v P₀ g r (r - 1 - j) ⬝ᵥ lesson v P₀ g r (r - 1 - j))
        = 1 / 2 * ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M) + (b A c i ⬝ᵥ b A c i)
          * ∑ j ∈ range (q + 1), lesson v P₀ g r (r - 1 - j) ⬝ᵥ lesson v P₀ g r (r - 1 - j)) := fun i => by
      rw [sum_range_succ _ q, now, hl]; ring
    rw [sum_congr rfl fun i _ => fin i]
    generalize (∑ i ∈ range m, 1 / 2 * ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M) + (b A c i ⬝ᵥ b A c i)
      * ∑ j ∈ range (q + 1), lesson v P₀ g r (r - 1 - j) ⬝ᵥ lesson v P₀ g r (r - 1 - j))) = T
    rw [sum_range_succ _ q, now]
    ring

/-- What a unit of doubt taken is worth to `m` turns of use, twice over. -/
def S (A : ℕ → Matrix d d ℝ) (c : ℕ → d → ℝ) (m : ℕ) : ℝ := ∑ i ∈ range m, b A c i ⬝ᵥ b A c i

omit [DecidableEq k] in
/-- **What `r` looks fixed beforehand and `m` turns of use bring**, to the letter. -/
theorem looks (hF : Fresh μ) (m : ℕ) (x : d → ℝ) :
    Sound μ v A c (lookUse v A c M₀ P₀ g r) (m + r) [] x M₀ P₀
      ∧ J μ v A c (lookUse v A c M₀ P₀ g r) (m + r) [] x M₀ P₀
        = B A c (m + r) ⬝ᵥ x + (∑ i ∈ range m, (b A c i ᵥ* M₀) ⬝ᵥ (b A c i ᵥ* M₀)) / 2
          + ∑ j ∈ range r, ((b A c (m + j) ᵥ* M₀) ⬝ᵥ g (r - 1 - j) - g (r - 1 - j) ⬝ᵥ g (r - 1 - j) / 2
            + S A c m * (told v (unsure v P₀ g (r - 1 - j)) (g (r - 1 - j))
                ⬝ᵥ told v (unsure v P₀ g (r - 1 - j)) (g (r - 1 - j))) / 2) := by
  obtain ⟨s, e⟩ := looks_from (μ := μ) (v := v) (A := A) (c := c) (M₀ := M₀) (P₀ := P₀) (g := g) (r := r) hF m r []
    x (by simp)
  refine ⟨s, e.trans ?_⟩
  have l : ∑ j ∈ range r, lesson v P₀ g r (r - 1 - j) ⬝ᵥ lesson v P₀ g r (r - 1 - j)
      = ∑ j ∈ range r, told v (unsure v P₀ g (r - 1 - j)) (g (r - 1 - j))
          ⬝ᵥ told v (unsure v P₀ g (r - 1 - j)) (g (r - 1 - j)) := by
    refine sum_congr rfl fun j hj => ?_
    have : r - 1 - j < r := by have := mem_range.1 hj; omega
    simp [lesson, this]
  simp only [held]
  rw [l]
  have half : ∀ K : ℝ, ∑ i ∈ range m, 1 / 2 * ((b A c i ᵥ* M₀) ⬝ᵥ (b A c i ᵥ* M₀) + (b A c i ⬝ᵥ b A c i) * K)
      = (∑ i ∈ range m, (b A c i ᵥ* M₀) ⬝ᵥ (b A c i ᵥ* M₀)) / 2 + S A c m * K / 2 := fun K => by
    rw [← mul_sum, sum_add_distrib, ← sum_mul, ← S]; ring
  rw [half]
  simp only [sum_add_distrib, sum_sub_distrib, ← sum_div, ← mul_sum, sum_neg_distrib]
  ring

/-! ### Looks along ways that don't meet -/

/-- `r` ways that don't meet, each with its own doubt. -/
structure Ways (P : Matrix k k ℝ) (l : ℕ → ℝ) (e : ℕ → k → ℝ) (r : ℕ) : Prop where
  pos : ∀ j < r, 0 < l j
  one : ∀ j < r, e j ⬝ᵥ e j = 1
  apart : ∀ i < r, ∀ j < r, i ≠ j → e i ⬝ᵥ e j = 0
  way : ∀ j < r, P *ᵥ e j = l j • e j

variable {l ε : ℕ → ℝ} {e w : ℕ → k → ℝ}

omit [DecidableEq k] in
/-- Such looks don't stand in each other's light, nor in that of what is known for sure (`w`). -/
lemma clear (H : Ways P₀ l e r) (hw : ∀ j, P₀ *ᵥ w j = 0) (hl : ∀ i < r, ∀ j, e i ⬝ᵥ w j = 0) :
    ∀ t ≤ r, (∀ j < r, t ≤ j → unsure v P₀ (fun j => w j + ε j • e j) t *ᵥ e j = l j • e j)
      ∧ ∀ j, unsure v P₀ (fun j => w j + ε j • e j) t *ᵥ w j = 0 := by
  intro t
  induction t with
  | zero => exact fun _ => ⟨fun j hj _ => H.way j hj, hw⟩
  | succ t ih =>
    intro ht
    obtain ⟨a, b⟩ := ih (by omega)
    set Q := unsure v P₀ (fun j => w j + ε j • e j) t
    have Qg : Q *ᵥ (w t + ε t • e t) = (ε t * l t) • e t := by
      rw [mulVec_add, b, zero_add, mulVec_smul, a t (by omega) le_rfl, smul_smul]
    have step : ∀ y, unsure v P₀ (fun j => w j + ε j • e j) (t + 1) *ᵥ y
        = Q *ᵥ y - ((width v Q (w t + ε t • e t))⁻¹ * (ε t * l t * (e t ⬝ᵥ y))) • (Q *ᵥ (w t + ε t • e t)) := by
      intro y
      have s : unsure v P₀ (fun j => w j + ε j • e j) (t + 1) = left v Q (w t + ε t • e t) := rfl
      have d : (Q *ᵥ (w t + ε t • e t)) ⬝ᵥ y = ε t * l t * (e t ⬝ᵥ y) := by rw [Qg, smul_dotProduct, smul_eq_mul]
      rw [s, left, sub_mulVec, smul_mulVec, vecMulVec_mulVec, d, op_smul_eq_smul, smul_smul]
    refine ⟨fun j hj tj => ?_, fun j => ?_⟩
    · rw [step, a j hj (by omega), H.apart t (by omega) j hj (by omega)]; simp
    · rw [step, b, hl t (by omega)]; simp

omit [DecidableEq k] in
lemma taught (hv : 0 < v) (H : Ways P₀ l e r) (hw : ∀ j, P₀ *ᵥ w j = 0) (hl : ∀ i < r, ∀ j, e i ⬝ᵥ w j = 0)
    {t : ℕ} (ht : t < r) :
    told v (unsure v P₀ (fun j => w j + ε j • e j) t) (w t + ε t • e t)
        ⬝ᵥ told v (unsure v P₀ (fun j => w j + ε j • e j) t) (w t + ε t • e t)
      = l t ^ 2 * ε t ^ 2 / (v + l t * ε t ^ 2) := by
  obtain ⟨a, b⟩ := clear (v := v) (ε := ε) H hw hl t ht.le
  set Q := unsure v P₀ (fun j => w j + ε j • e j) t
  have Qg : Q *ᵥ (w t + ε t • e t) = (ε t * l t) • e t := by
    rw [mulVec_add, b, zero_add, mulVec_smul, a t ht le_rfl, smul_smul]
  have wd : width v Q (w t + ε t • e t) = v + l t * ε t ^ 2 := by
    rw [width, Qg, dotProduct_smul, add_dotProduct, dotProduct_comm (w t), hl t ht, smul_dotProduct, H.one t ht]
    simp only [smul_eq_mul]; ring
  have p : 0 < v + l t * ε t ^ 2 := by have := H.pos t ht; positivity
  rw [told, Qg, wd, smul_smul, smul_dotProduct, dotProduct_smul, H.one t ht]
  simp only [smul_eq_mul, mul_one]
  calc _ = (√(v + l t * ε t ^ 2) * √(v + l t * ε t ^ 2))⁻¹ * (ε t * l t) ^ 2 := by rw [mul_inv]; ring
    _ = _ := by rw [Real.mul_self_sqrt p.le]; field_simp

/-- The size a try should have, squared. -/
noncomputable def size (s v l : ℝ) : ℝ := max (√s * √v - v / l) 0

/-- What the try then brings. -/
noncomputable def gain (s v l : ℝ) : ℝ := max (l * √s - √v) 0 ^ 2 / (2 * l)

/-- **The size of a try and whether it is worth it.** No other size `x = ε²` does better. -/
theorem best_size {s v l : ℝ} (hs : 0 ≤ s) (hv : 0 < v) (hl : 0 < l) :
    s * (l ^ 2 * size s v l / (v + l * size s v l)) / 2 - size s v l / 2 = gain s v l
      ∧ ∀ x, 0 ≤ x → s * (l ^ 2 * x / (v + l * x)) / 2 - x / 2 ≤ gain s v l := by
  obtain ⟨a, a0, rfl⟩ : ∃ a, 0 ≤ a ∧ s = a ^ 2 := ⟨√s, Real.sqrt_nonneg _, (Real.sq_sqrt hs).symm⟩
  obtain ⟨n, n0, rfl⟩ : ∃ n, 0 < n ∧ v = n ^ 2 := ⟨√v, Real.sqrt_pos.2 hv, (Real.sq_sqrt hv.le).symm⟩
  have sz : size (a ^ 2) (n ^ 2) l = n / l * max (l * a - n) 0 := by
    rw [size, Real.sqrt_sq a0, Real.sqrt_sq n0.le, mul_max_of_nonneg _ _ (by positivity), mul_zero]
    congr 1; field_simp
  rw [sz, gain, Real.sqrt_sq a0, Real.sqrt_sq n0.le]
  rcases le_total (l * a - n) 0 with h | h
  · rw [max_eq_right h]
    refine ⟨by simp, fun x x0 => ?_⟩
    have p : 0 < n ^ 2 + l * x := by positivity
    have : a ^ 2 * (l ^ 2 * x / (n ^ 2 + l * x)) ≤ x := by
      rw [← mul_div_assoc, div_le_iff₀ p]
      have : (l * a) ^ 2 ≤ n ^ 2 := pow_le_pow_left₀ (by positivity) (by linarith) 2
      nlinarith [mul_le_mul_of_nonneg_right this x0, mul_nonneg hl.le (mul_nonneg x0 x0)]
    simp; linarith
  · rw [max_eq_left h]
    refine ⟨?_, fun x x0 => ?_⟩
    · have a1 : 0 < a := by by_contra q; have : a = 0 := le_antisymm (not_lt.1 q) a0; subst this; simp at h; linarith
      have : n ^ 2 + l * (n / l * (l * a - n)) = n * (l * a) := by field_simp; ring
      rw [this]; field_simp
    · have p : 0 < n ^ 2 + l * x := by positivity
      rw [← sub_nonneg]
      have : (l * a - n) ^ 2 / (2 * l) - (a ^ 2 * (l ^ 2 * x / (n ^ 2 + l * x)) / 2 - x / 2)
          = (l * a * n - (n ^ 2 + l * x)) ^ 2 / (2 * l * (n ^ 2 + l * x)) := by field_simp; ring
      rw [this]; positivity

omit [DecidableEq d] in
lemma S_nonneg (m : ℕ) : 0 ≤ S A c m := sum_nonneg fun i _ => by simpa using dotProduct_star_self_nonneg (b A c i)

omit [DecidableEq k] in
/-- **A floor from anywhere.** Look along each way with its own size, on the side the weights favour. -/
theorem floor (hF : Fresh μ) (hv : 0 < v) (m : ℕ) (x : d → ℝ) (M : Matrix d k ℝ) {P : Matrix k k ℝ}
    (H : Ways P l e r) :
    ∃ π : Way d k, Sound μ v A c π (m + r) [] x M P ∧
      B A c (m + r) ⬝ᵥ x + (∑ i ∈ range m, (b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M)) / 2
        + ∑ j ∈ range r, gain (S A c m) v (l j) ≤ J μ v A c π (m + r) [] x M P := by
  set σ : ℕ → ℝ := fun t => if 0 ≤ (b A c (m + (r - 1 - t)) ᵥ* M) ⬝ᵥ e t then 1 else -1 with hσ
  have σ2 : ∀ t, σ t ^ 2 = 1 := fun t => by simp only [hσ]; split_ifs <;> norm_num
  have σp : ∀ t, 0 ≤ σ t * ((b A c (m + (r - 1 - t)) ᵥ* M) ⬝ᵥ e t) := fun t => by
    simp only [hσ]; split_ifs with q
    · simpa using q
    · linarith [not_le.1 q]
  set ε : ℕ → ℝ := fun t => σ t * √(size (S A c m) v (l t)) with hε
  have ε2 : ∀ t, ε t ^ 2 = size (S A c m) v (l t) := fun t => by
    simp only [hε, mul_pow, σ2, one_mul]; exact Real.sq_sqrt (le_max_right _ _)
  obtain ⟨s, q⟩ := looks (μ := μ) (v := v) (A := A) (c := c) (M₀ := M) (P₀ := P)
    (g := fun j => (0 : ℕ → k → ℝ) j + ε j • e j) (r := r) hF m x
  refine ⟨_, s, ?_⟩
  rw [q, ← sum_range_reflect (fun j => gain (S A c m) v (l j))]
  refine add_le_add_right (sum_le_sum fun j hj => ?_) _
  have jr : r - 1 - j < r := by have := mem_range.1 hj; omega
  have back : r - 1 - (r - 1 - j) = j := by have := mem_range.1 hj; omega
  rw [taught hv H (by simp) (by simp) jr, ε2]
  simp only [Pi.zero_apply, zero_add, dotProduct_smul, smul_dotProduct, smul_eq_mul, H.one _ jr, mul_one]
  have f := (best_size (S_nonneg (A := A) (c := c) m) hv (H.pos _ jr)).1
  have g0 : 0 ≤ ε (r - 1 - j) * ((b A c (m + j) ᵥ* M) ⬝ᵥ e (r - 1 - j)) := by
    have := mul_nonneg (Real.sqrt_nonneg (size (S A c m) v (l (r - 1 - j)))) (σp (r - 1 - j))
    rw [back] at this
    simp only [hε]; linarith
  have := ε2 (r - 1 - j)
  rw [sq] at this
  rw [this]
  linarith

omit [DecidableEq k] in
/-- **A floor where nothing is half known.** The looks are laid on top of use, and no turn's use is lost. -/
theorem floor_fresh (hF : Fresh μ) (hv : 0 < v) (m : ℕ) (x : d → ℝ) {M : Matrix d k ℝ} {P : Matrix k k ℝ}
    (hP : P.PosSemidef) (hM : M * P = 0) (H : Ways P l e r) :
    ∃ π : Way d k, Sound μ v A c π (m + r) [] x M P ∧
      B A c (m + r) ⬝ᵥ x + (∑ i ∈ range (m + r), (b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M)) / 2
        + ∑ j ∈ range r, gain (S A c m) v (l j) = J μ v A c π (m + r) [] x M P := by
  set ε : ℕ → ℝ := fun t => √(size (S A c m) v (l t)) with hε
  have ε2 : ∀ t, ε t ^ 2 = size (S A c m) v (l t) := fun t => Real.sq_sqrt (le_max_right _ _)
  have hw : ∀ y : d → ℝ, P *ᵥ (y ᵥ* M) = 0 := fun y => by
    rw [← BamdpLearntAnyway.sym hP, mulVec_transpose, vecMul_vecMul, hM, vecMul_zero]
  have hl : ∀ i < r, ∀ y : d → ℝ, e i ⬝ᵥ (y ᵥ* M) = 0 := fun i hi y => by
    have := dot_sym hP (e i) (y ᵥ* M)
    rw [hw, H.way i hi, dotProduct_zero, dotProduct_smul, smul_eq_mul] at this
    rw [dotProduct_comm]
    exact (mul_eq_zero.1 this.symm).resolve_left (H.pos i hi).ne'
  obtain ⟨s, q⟩ := looks (μ := μ) (v := v) (A := A) (c := c) (M₀ := M) (P₀ := P)
    (g := fun j => b A c (m + (r - 1 - j)) ᵥ* M + ε j • e j) (r := r) hF m x
  refine ⟨_, s, ?_⟩
  rw [q, sum_range_add, add_div, ← sum_range_reflect (fun j => gain (S A c m) v (l j)), add_assoc, add_assoc, add_assoc,
    sum_div (range r), ← sum_add_distrib]
  congr 2
  refine sum_congr rfl fun j hj => ?_
  have jr : r - 1 - j < r := by have := mem_range.1 hj; omega
  have back : r - 1 - (r - 1 - j) = j := by have := mem_range.1 hj; omega
  rw [taught (w := fun j => b A c (m + (r - 1 - j)) ᵥ* M) hv H (fun j => hw _) (fun i hi j => hl i hi _) jr, ε2, back]
  have f := (best_size (S_nonneg (A := A) (c := c) m) hv (H.pos _ jr)).1
  simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, H.one _ jr, mul_one, hl _ jr,
    dotProduct_comm _ (e (r - 1 - j)), mul_zero, add_zero, zero_add]
  have := ε2 (r - 1 - j)
  linear_combination (-1 : ℝ) * f + this / 2

end BamdpSizeOfATry

#print axioms BamdpSizeOfATry.looks
#print axioms BamdpSizeOfATry.best_size
#print axioms BamdpSizeOfATry.floor
#print axioms BamdpSizeOfATry.floor_fresh
