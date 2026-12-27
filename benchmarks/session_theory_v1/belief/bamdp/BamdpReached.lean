import BamdpBodyShows

/-!
# What departures can reach they teach, in a body without noise

`BamdpBodyShows` needed the state to have noise of its own. Here there is none: the next state is `A s + B a`, and all that isn't settled beforehand is what the agent drew. Use is ANY function of the draws so far, a departure is drawn afresh each turn.

* `spread`: the mean square about the mean. `onward`: what a state is spread by goes on into state and act together, but for what use hides.
* `gram`: `gram 0 = 0`, `gram (j + 1) P = (t / 2) gram j (Aᵀ P) + (u / 2) |Bᵀ P|²`: how far departures of spread `u` reach way `P` in `j` turns, each turn on the way costing a share `t / 2` with `t m ≤ u / 2`, `m` the spread of use.
* `reached`: the state after `j` turns has spread at least `gram j P` in each way `P`.
* `learned`: let `gram j P ≥ γ |P|²` for all `P`. Then `j + 1` turns take the doubt about the whole body down by at least `κ / D` on the scale `height`, for `κ ≤ u / 2`, `κ ≤ t γ / 2`.

**Reading.** Noise of the body isn't needed. What an agent can move it learns about, by the same departures, whatever use does: that `gram j` leaves no way out is that `j` turns of acts can move the state every way (by hand: it is a weighted sum of `|Bᵀ (Aᵀ)ⁱ P|²`, `i < j`). A way that acts can't move and that has no noise isn't taught by departures; what the agent meets of it is the same whatever it does.

## Limits

* `γ` falls like `(t / 2)ʲ`: far reaches are taught slowly if use answers strongly beside its departures. That is an upper side; nothing here says it is so slow.
* The next state is linear in state and act. Doubt is counted as for looks with noise 1: with nothing at all in the way of a look a body linear in what is hidden would be known after as many looks as ways.
* What departures cost by way of later states isn't here. All `φ` at most 1 long.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace Reached
open ShapeConvex Drawn LessToLearn PaidByDoubt CheapForecast

universe v₁
variable {k n : Type*} {S : Type v₁} [Fintype k] [DecidableEq k] [Fintype n] [DecidableEq n] [Fintype S]

/-- Mean square about the mean. -/
def spread {Ω : Type*} [Fintype Ω] (r : Ω → ℝ) (f : Ω → ℝ) : ℝ := ∑ o, r o * (f o - ∑ q, r q * f q) ^ 2

/-- A draw apart from the rest adds its own spread; the rest keeps half of its first part, but for the second. -/
lemma onward {Ξ : Type*} [Fintype Ξ] {r : Ξ → ℝ} (r0 : ∀ i, 0 ≤ r i) (r1 : ∑ i, r i = 1) {p : S → ℝ} (p1 : ∑ s, p s = 1) (f h : Ξ → ℝ) {c : S → ℝ} (c0 : ∑ s, p s * c s = 0) {t : ℝ} (t0 : 0 ≤ t) (t1 : t ≤ 1) :
    t / 2 * spread r f - t * spread r h + ∑ s, p s * c s ^ 2 ≤ spread (fun o : Ξ × S => r o.1 * p o.2) fun o => f o.1 + h o.1 + c o.2 := by
  set F := ∑ i, r i * f i with hF
  set G := ∑ i, r i * h i with hG
  have mid : ∑ q : Ξ × S, r q.1 * p q.2 * (f q.1 + h q.1 + c q.2) = F + G := by
    rw [Fintype.sum_prod_type]
    have : ∀ i s, r i * p s * (f i + h i + c s) = (r i * f i + r i * h i) * p s + r i * (p s * c s) := fun i s => by ring
    simp only [this, sum_add_distrib, ← mul_sum, p1, c0, mul_one, mul_zero, add_zero, hF, hG]
  set a : Ξ → ℝ := fun i => f i - F
  set b : Ξ → ℝ := fun i => h i - G
  have all : spread (fun o : Ξ × S => r o.1 * p o.2) (fun o => f o.1 + h o.1 + c o.2) = ∑ i, r i * (a i + b i) ^ 2 + ∑ s, p s * c s ^ 2 := by
    unfold spread
    simp only [mid]
    rw [Fintype.sum_prod_type]
    have : ∀ i s, r i * p s * (f i + h i + c s - (F + G)) ^ 2 = r i * (a i + b i) ^ 2 * p s + 2 * r i * (a i + b i) * (p s * c s) + r i * (p s * c s ^ 2) := fun i s => by simp only [a, b]; ring
    simp only [this, sum_add_distrib, ← mul_sum, p1, c0, mul_one, mul_zero, add_zero, ← sum_mul, r1, one_mul]
  rw [all]
  have A0 : 0 ≤ ∑ i, r i * (a i + b i) ^ 2 := sum_nonneg fun i _ => mul_nonneg (r0 i) (sq_nonneg _)
  have half : spread r f / 2 - spread r h ≤ ∑ i, r i * (a i + b i) ^ 2 := by
    have : spread r f ≤ 2 * ∑ i, r i * (a i + b i) ^ 2 + 2 * spread r h := by
      unfold spread
      rw [mul_sum, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun i _ => ?_
      change r i * a i ^ 2 ≤ 2 * (r i * (a i + b i) ^ 2) + 2 * (r i * b i ^ 2)
      nlinarith [mul_nonneg (r0 i) (sq_nonneg (a i + 2 * b i))]
    linarith
  have h1 := mul_le_mul_of_nonneg_left half t0
  have h2 := mul_le_mul_of_nonneg_right t1 A0
  linarith

/-- The draws of `j` turns. -/
def Past (S : Type v₁) : ℕ → Type v₁
  | 0 => PUnit
  | j + 1 => Past S j × S

instance fin : ∀ j, Fintype (Past S j)
  | 0 => inferInstanceAs (Fintype PUnit)
  | j + 1 => letI := fin j; inferInstanceAs (Fintype (Past S j × S))

/-- How likely they are. -/
def chance (p : S → ℝ) : ∀ j, Past S j → ℝ
  | 0, _ => 1
  | j + 1, o => chance p j o.1 * p o.2

lemma chance_nonneg {p : S → ℝ} (p0 : ∀ s, 0 ≤ p s) : ∀ j o, 0 ≤ chance p j o
  | 0, _ => zero_le_one
  | j + 1, o => mul_nonneg (chance_nonneg p0 j o.1) (p0 o.2)

lemma chance_one {p : S → ℝ} (p1 : ∑ s, p s = 1) : ∀ j, ∑ o, chance p j o = 1
  | 0 => by
    change ∑ _o : PUnit, (1 : ℝ) = 1
    simp
  | j + 1 => by
    change ∑ o : Past S j × S, chance p j o.1 * p o.2 = 1
    rw [Fintype.sum_prod_type]; simp only [← mul_sum, p1, mul_one, chance_one p1 j]

variable (A : Matrix k k ℝ) (B : Matrix k n ℝ) (g : ∀ j, Past S j → n → ℝ) (w : S → n → ℝ) (s₀ : k → ℝ)

/-- The state after `j` turns, from `s₀`, with use `g`. -/
def state : ∀ j, Past S j → k → ℝ
  | 0, _ => s₀
  | j + 1, o => A *ᵥ state j o.1 + B *ᵥ (g j o.1 + w o.2)

/-- State and act of the turn after `j`. -/
def feature (j : ℕ) (o : Past S j) (s : S) : k ⊕ n → ℝ := Sum.elim (state A B g w s₀ j o) (g j o + w s)

/-- What is known after `j` turns. -/
def known (R : Matrix (k ⊕ n) (k ⊕ n) ℝ) : ∀ j, Past S j → Matrix (k ⊕ n) (k ⊕ n) ℝ
  | 0, _ => R
  | j + 1, o => known R j o.1 + one (feature A B g w s₀ j o.1 o.2)

/-- How far departures reach way `P` in `j` turns, at least. -/
noncomputable def gram (u t : ℝ) : ℕ → (k → ℝ) → ℝ
  | 0, _ => 0
  | j + 1, P => t / 2 * gram u t j (Aᵀ *ᵥ P) + u / 2 * ((Bᵀ *ᵥ P) ⬝ᵥ (Bᵀ *ᵥ P))

variable {A B g w s₀}
variable {p : S → ℝ} {u t m : ℝ}

/-- One turn, for a way `P` of the state and `Q` of the act. -/
lemma one_on (p0 : ∀ s, 0 ≤ p s) (p1 : ∑ s, p s = 1) (w0 : ∑ s, p s • w s = 0) (t0 : 0 ≤ t) (t1 : t ≤ 1) (tm : t * m ≤ u / 2) (departs : ∀ y, u * (y ⬝ᵥ y) ≤ ∑ s, p s * (w s ⬝ᵥ y) ^ 2)
    {j : ℕ} (answers : ∀ Q, spread (chance p j) (fun o => g j o ⬝ᵥ Q) ≤ m * (Q ⬝ᵥ Q)) (P : k → ℝ) (Q : n → ℝ) :
    t / 2 * spread (chance p j) (fun o => state A B g w s₀ j o ⬝ᵥ P) + u / 2 * (Q ⬝ᵥ Q)
      ≤ spread (fun o : Past S j × S => chance p j o.1 * p o.2) fun o => state A B g w s₀ j o.1 ⬝ᵥ P + g j o.1 ⬝ᵥ Q + w o.2 ⬝ᵥ Q := by
  have flat : ∑ s, p s * (w s ⬝ᵥ Q) = 0 := by
    have : (∑ s, p s • w s) ⬝ᵥ Q = 0 := by rw [w0, zero_dotProduct]
    rw [sum_dotProduct] at this
    simpa only [smul_dotProduct, smul_eq_mul] using this
  have h := onward (chance_nonneg p0 j) (chance_one p1 j) p1 (fun o => state A B g w s₀ j o ⬝ᵥ P) (fun o => g j o ⬝ᵥ Q) flat t0 t1
  have h1 := mul_le_mul_of_nonneg_left (answers Q) t0
  have h2 := mul_le_mul_of_nonneg_right tm (show 0 ≤ Q ⬝ᵥ Q from sum_nonneg fun i _ => mul_self_nonneg _)
  have h3 := departs Q
  linarith

/-- **What departures reach**, whatever use does. -/
theorem reached (p0 : ∀ s, 0 ≤ p s) (p1 : ∑ s, p s = 1) (w0 : ∑ s, p s • w s = 0) (t0 : 0 ≤ t) (t1 : t ≤ 1) (tm : t * m ≤ u / 2) (departs : ∀ y, u * (y ⬝ᵥ y) ≤ ∑ s, p s * (w s ⬝ᵥ y) ^ 2) :
    ∀ j, (∀ i < j, ∀ Q, spread (chance p i) (fun o => g i o ⬝ᵥ Q) ≤ m * (Q ⬝ᵥ Q)) → ∀ P, gram A B u t j P ≤ spread (chance p j) fun o => state A B g w s₀ j o ⬝ᵥ P
  | 0, _, P => sum_nonneg fun o _ => mul_nonneg (chance_nonneg p0 0 o) (sq_nonneg _)
  | j + 1, answers, P => by
    have ih := reached p0 p1 w0 t0 t1 tm departs j (fun i hi => answers i (by omega)) (Aᵀ *ᵥ P)
    have h := one_on (A := A) (B := B) (s₀ := s₀) p0 p1 w0 t0 t1 tm departs (answers j (by omega)) (Aᵀ *ᵥ P) (Bᵀ *ᵥ P)
    have e : ∀ o : Past S j × S, state A B g w s₀ j o.1 ⬝ᵥ Aᵀ *ᵥ P + g j o.1 ⬝ᵥ Bᵀ *ᵥ P + w o.2 ⬝ᵥ Bᵀ *ᵥ P = state A B g w s₀ (j + 1) o ⬝ᵥ P := fun o => by
      change _ = (A *ᵥ state A B g w s₀ j o.1 + B *ᵥ (g j o.1 + w o.2)) ⬝ᵥ P
      rw [add_dotProduct, mulVec_add, add_dotProduct, mulVec_transpose, mulVec_transpose, dotProduct_comm (A *ᵥ _) P, dotProduct_comm (B *ᵥ g j o.1) P, dotProduct_comm (B *ᵥ w o.2) P, dotProduct_mulVec, dotProduct_mulVec, dotProduct_mulVec,
        dotProduct_comm _ (P ᵥ* A), dotProduct_comm _ (P ᵥ* B), dotProduct_comm _ (P ᵥ* B)]
      ring
    simp only [e] at h
    have := mul_le_mul_of_nonneg_left ih (by linarith : 0 ≤ t / 2)
    refine le_trans ?_ h
    simp only [gram]; linarith

lemma known_up {R : Matrix (k ⊕ n) (k ⊕ n) ℝ} (hR : R.PosDef) : ∀ j (o : Past S j), (known A B g w s₀ R j o).PosDef ∧ ∀ y, y ⬝ᵥ R *ᵥ y ≤ y ⬝ᵥ known A B g w s₀ R j o *ᵥ y
  | 0, _ => ⟨hR, fun _ => le_rfl⟩
  | j + 1, o => by
    obtain ⟨h1, h2⟩ := known_up hR j o.1
    refine ⟨h1.add_posSemidef (one_pos _), fun y => (h2 y).trans ?_⟩
    change _ ≤ y ⬝ᵥ (known A B g w s₀ R j o.1 + one _) *ᵥ y
    rw [add_mulVec, dotProduct_add, one_form]
    linarith [sq_nonneg (feature A B g w s₀ j o.1 o.2 ⬝ᵥ y)]

/-- **And what they reach they teach.** -/
theorem learned [Nonempty (k ⊕ n)] {R : Matrix (k ⊕ n) (k ⊕ n) ℝ} (hR : R.PosDef) (p0 : ∀ s, 0 ≤ p s) (p1 : ∑ s, p s = 1) (w0 : ∑ s, p s • w s = 0) (t0 : 0 ≤ t) (t1 : t ≤ 1) (tm : t * m ≤ u / 2) (departs : ∀ y, u * (y ⬝ᵥ y) ≤ ∑ s, p s * (w s ⬝ᵥ y) ^ 2)
    {j : ℕ} (answers : ∀ i ≤ j, ∀ Q, spread (chance p i) (fun o => g i o ⬝ᵥ Q) ≤ m * (Q ⬝ᵥ Q)) {γ κ : ℝ} (reach : ∀ P, γ * (P ⬝ᵥ P) ≤ gram A B u t j P) (κ0 : 0 ≤ κ) (k1 : κ ≤ u / 2) (k2 : κ ≤ t / 2 * γ)
    (short : ∀ o s, feature A B g w s₀ j o s ⬝ᵥ feature A B g w s₀ j o s ≤ 1) :
    ∑ o, chance p (j + 1) o * height (total (known A B g w s₀ R (j + 1) o)) ≤ height (total R) - κ / Fintype.card (k ⊕ n) := by
  let r : Past S j × S → ℝ := fun o => chance p j o.1 * p o.2
  let φ : Past S j × S → k ⊕ n → ℝ := fun o => feature A B g w s₀ j o.1 o.2
  have r0 : ∀ o, 0 ≤ r o := fun o => mul_nonneg (chance_nonneg p0 j o.1) (p0 o.2)
  have r1 : ∑ o, r o = 1 := chance_one p1 (j + 1)
  have seen : ∀ y, κ * (y ⬝ᵥ y) ≤ ∑ o, r o * ((φ o - ∑ q, r q • φ q) ⬝ᵥ y) ^ 2 := fun y => by
    set P : k → ℝ := fun i => y (Sum.inl i)
    set Q : n → ℝ := fun i => y (Sum.inr i)
    have yy : y ⬝ᵥ y = P ⬝ᵥ P + Q ⬝ᵥ Q := by simp only [dotProduct, Fintype.sum_sum_type, P, Q]
    have PP : 0 ≤ P ⬝ᵥ P := sum_nonneg fun i _ => mul_self_nonneg _
    have QQ : 0 ≤ Q ⬝ᵥ Q := sum_nonneg fun i _ => mul_self_nonneg _
    have dot : ∀ o, φ o ⬝ᵥ y = state A B g w s₀ j o.1 ⬝ᵥ P + g j o.1 ⬝ᵥ Q + w o.2 ⬝ᵥ Q := fun o => by
      rw [add_assoc, ← add_dotProduct]
      simp only [dotProduct, Fintype.sum_sum_type, φ, feature, Sum.elim_inl, Sum.elim_inr, P, Q]
    have e : ∑ o, r o * ((φ o - ∑ q, r q • φ q) ⬝ᵥ y) ^ 2 = spread r fun o => φ o ⬝ᵥ y := by
      unfold spread
      refine sum_congr rfl fun o _ => ?_
      rw [sub_dotProduct, sum_dotProduct]; simp only [smul_dotProduct, smul_eq_mul]
    rw [e]; simp only [dot]
    have h := one_on (A := A) (B := B) (s₀ := s₀) p0 p1 w0 t0 t1 tm departs (answers j le_rfl) P Q
    have h1 := mul_le_mul_of_nonneg_left ((reach P).trans (reached (s₀ := s₀) p0 p1 w0 t0 t1 tm departs j (fun i hi => answers i hi.le) P)) (by linarith : 0 ≤ t / 2)
    have h2 := mul_le_mul_of_nonneg_right k2 PP
    have h3 := mul_le_mul_of_nonneg_right k1 QQ
    refine le_trans ?_ h
    rw [yy]; linarith
  have h := (BodyShows.turn (p := r) (φ := φ) hR r0 r1 κ0 seen fun o => short o.1 o.2).2
  refine le_trans (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ?_ (r0 o)) h
  have k0 := known_up (A := A) (B := B) (g := g) (w := w) (s₀ := s₀) hR j o.1
  have a : (known A B g w s₀ R (j + 1) o).PosDef := k0.1.add_posSemidef (one_pos _)
  refine height_mono (sum_pos (fun i _ => FastThenSlow.way_pos a i) univ_nonempty) (sum_le_sum fun i _ => ih_anti (hR.add_posSemidef (one_pos _)) a (fun y => ?_) _)
  change y ⬝ᵥ (R + one (φ o)) *ᵥ y ≤ y ⬝ᵥ (known A B g w s₀ R j o.1 + one (φ o)) *ᵥ y
  rw [add_mulVec, add_mulVec, dotProduct_add, dotProduct_add]
  linarith [k0.2 y]

end Reached
end Bamdp
#print axioms Bamdp.Reached.onward
#print axioms Bamdp.Reached.reached
#print axioms Bamdp.Reached.learned
