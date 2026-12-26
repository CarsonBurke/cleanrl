import BamdpTrips
import BamdpLifeTame
import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# One life of a learner whose memory errs

`BamdpTrips` takes known acts to be right up to `δ`. Here `δ` is gone. A life is `E` trips of `T` acts, `N = E T`. The memory is least squares over given features. It hopes for what it reads plus `β` widths plus `ζ`, looks the best plan up under that hope, and writes every act between trips. Loss is charged by the widths of the acts that were lived.

**The theorem** (`one_life`; `life` and `life_few` for any reading). Pay and next state are linear in the features up to `ζr` and `ζs` an act, shown pay is noisy, the best worth has slope at most `Λ`, and the acts lived stay in `p` directions but for a rest `τ`. With `ζ = ζr + Λ ζs`, the loss against one who knows the world is at most the sum of
* **what only living can supply**: `T H Γ / c + 2 β √(N Γ (exp c - 1) / c)`, any `c > 0`, `Γ = p log (1 + N L / (p lam)) + N τ / lam`;
* **what the features can't hold**: `2 ζ N`;
* **the learner's own lag**: how much worse each act was than the best one by a perfect reader's hope from the same record. The acts may be any at all.

`β = √(lam |θ|² + N ζr²) + ρ + Λ √(lam |Θ|² + N ζs²)`, so misfit also enters the first part, as `2 ζ N √(Γ (exp c - 1) / c)`: amplified by the root of `Γ`. That is `p` times a logarithm. The number of all features is nowhere. `stays`: without lag, every act lived is one that was promising by what was known before the life (`cap`), so the `p` directions need only hold the promising acts.

**Outcomes or worth.** The theorem holds for both readings (`outcome_right`, `worth_right`), with the same amplification.
* Reading outcomes asks something of the world only: pay and next state fit, and the *best* worth is even. The learner makes its own hopes even, by lowering them to slope `Λ`; that never cuts below the best. The misfit can be read off the record.
* Reading worth, as a critic does, asks that pay plus hope be linear in the features for *every hope that arises*. `Λ` is not in it, but its misfit is in units of worth, and moves with the hopes.
* In both the error of a trip is `T` errors of an act. Its share of `T H` doesn't grow with `T` if worth is even, in the one through `Λ`, in the other through the size of what is fitted. `even_of_damped`: a body in which differences die out has such a `Λ`, the same for every `T`.

**The split.**
* `split`: the same for one trip, with `gain`, what this trip added to the record. `gain` is read off the record, lag off the record and the acts. So a trip that lacks more than its gain and the misfit allow lacks it by lag.
* `all_lag`: where the record settles everything, the loss is exactly the lag.
* `no_lag`: a learner without lag exists and needs nothing but its record. More living isn't what removes lag.
* That the first part can't be dropped: `BamdpTrips.must_pay`.

**Noise.** `quiet`: noise in shown pay with mean 0, no wilder than normal noise of size `v`, acts chosen by all that was shown: with chance `1 - δ` the premise on `ρ` holds at all times up to `n` at once if `ρ² ≥ v (Γ + 2 log (1 / δ))`. The noise is read apart from hope, so no covering of hopes is needed. `on_tape`: the records of the life are of the form `quiet` speaks of.

What it does not say.
* The features are given, and `β`, `ζ`, `Λ` are known to the learner. Fits hold for every state and act, not only near the lived ones: hope looks everywhere.
* The world is deterministic. Only pay is shown with noise.
* Acts lived with lag may lie outside the `p` directions; `life_few` then asks for directions that hold them too.
* The misfit is taken at its worst: all errors of a life may lean the same way. Errors that lean at random do much less harm.
* The first part bounds what living must supply; it isn't what this life did lack for want of it. Lag likewise is an upper charge, exact only in `all_lag`.
* Finding the best plan under hope isn't counted; a plan that is missed is lag.
* Not new: the self-normalised bound (Abbasi-Yadkori, Pál, Szepesvári), optimism with linear features and misfit times the root of the dimension (Jin, Yang, Wang, Jordan). That such amplification can't be avoided in general: Du, Kakade, Wang, Yang; Lattimore, Szepesvári, Weisz.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace Reading
open Loops Trips

/-! ### Volume pays for the widths of a whole trip at once -/

section Volume
variable {k E : Type*} [Fintype k] [DecidableEq k] {lam : ℝ} {φ : E → k → ℝ}

lemma width_nonneg (h : 0 < lam) (K : List E) (x : k → ℝ) : 0 ≤ width lam φ K x := Gaussian.form_nonneg (info_pos h K).inv x

/-- One write shrinks no width by more than the factor by which it raises the volume. -/
lemma width_step (h : 0 < lam) (K : List E) (e : E) (x : k → ℝ) : width lam φ K x ≤ (1 + width lam φ K (φ e)) * width lam φ (e :: K) x := by
  set y := (info lam φ K)⁻¹ *ᵥ x with hy
  have hA := info_pos (φ := φ) h K
  have hB := info_pos (φ := φ) h (e :: K)
  have hw := width_nonneg (φ := φ) h K (φ e)
  have h1 : info lam φ K *ᵥ y = x := back h K x
  have h2 : y ⬝ᵥ info lam φ K *ᵥ y = width lam φ K x := by rw [h1, dotProduct_comm]; rfl
  have h3 : (φ e ⬝ᵥ y) ^ 2 ≤ width lam φ K (φ e) * width lam φ K x := Gaussian.form_sq_le hA.inv (φ e) x
  have h4 : y ⬝ᵥ info lam φ (e :: K) *ᵥ y ≤ (1 + width lam φ K (φ e)) * width lam φ K x := by
    have : y ⬝ᵥ info lam φ (e :: K) *ᵥ y = y ⬝ᵥ info lam φ K *ᵥ y + (φ e ⬝ᵥ y) ^ 2 := by
      rw [info_form, info_form, List.map_cons, List.sum_cons]; ring
    rw [this, h2]; linarith
  have h5 := Gaussian.form_sq_le hB.inv x (info lam φ (e :: K) *ᵥ y)
  have h6 : (info lam φ (e :: K))⁻¹ *ᵥ info lam φ (e :: K) *ᵥ y = y := by rw [mulVec_mulVec, nonsing_inv_mul _ hB.det_pos.ne'.isUnit, one_mulVec]
  rw [h6, dotProduct_comm (info lam φ (e :: K) *ᵥ y) y] at h5
  have h7 : x ⬝ᵥ y = width lam φ K x := rfl
  rw [h7] at h5
  rcases (width_nonneg (φ := φ) h K x).eq_or_lt with h8 | h8
  · rw [← h8]; exact mul_nonneg (by linarith) (width_nonneg h _ _)
  · refine le_of_mul_le_mul_right ?_ h8
    calc _ = width lam φ K x ^ 2 := by ring
      _ ≤ width lam φ (e :: K) x * ((1 + width lam φ K (φ e)) * width lam φ K x) := h5.trans (mul_le_mul_of_nonneg_left h4 (width_nonneg h _ _))
      _ = _ := by ring

/-- What the writes `l` add to the record `K`, in nats times two. -/
noncomputable def gain (lam : ℝ) (φ : E → k → ℝ) (K : List E) : List E → ℝ
  | [] => 0
  | e :: l => Real.log (1 + width lam φ (l ++ K) (φ e)) + gain lam φ K l

lemma gain_nonneg (h : 0 < lam) (K : List E) : ∀ l : List E, 0 ≤ gain lam φ K l
  | [] => le_rfl
  | _ :: l => add_nonneg (Real.log_nonneg (by linarith [width_nonneg (φ := φ) h (l ++ K) (φ ‹E›)])) (gain_nonneg h K l)

lemma gain_append (K l' : List E) : ∀ l : List E, gain lam φ K (l ++ l') = gain lam φ (l' ++ K) l + gain lam φ K l'
  | [] => by simp [gain]
  | e :: l => by
    have : (l ++ l') ++ K = l ++ (l' ++ K) := List.append_assoc _ _ _
    simp only [List.cons_append, gain, gain_append K l' l, this]; ring

/-- The widths of all acts of a trip, seen from its start, are paid by what the trip adds. -/
lemma widths (h : 0 < lam) (K : List E) : ∀ l : List E, 1 + (l.map fun e => width lam φ K (φ e)).sum ≤ Real.exp (gain lam φ K l) ∧ ∀ x, width lam φ K x ≤ Real.exp (gain lam φ K l) * width lam φ (l ++ K) x
  | [] => ⟨by simp [gain], fun x => by simp [gain]⟩
  | e :: l => by
    obtain ⟨h1, h2⟩ := widths h K l
    have h3 := width_nonneg (φ := φ) h (l ++ K) (φ e)
    have h4 : Real.exp (gain lam φ K (e :: l)) = Real.exp (gain lam φ K l) * (1 + width lam φ (l ++ K) (φ e)) := by
      rw [gain, Real.exp_add, Real.exp_log (by linarith), mul_comm]
    refine ⟨?_, fun x => ?_⟩
    · rw [h4, List.map_cons, List.sum_cons]; linarith [h2 (φ e)]
    · rw [h4, mul_assoc]
      exact (h2 x).trans (mul_le_mul_of_nonneg_left (width_step h (l ++ K) e x) (Real.exp_pos _).le)

lemma gain_less (h : 0 < lam) (K : List E) : ∀ l : List E, gain lam φ K l ≤ gain lam φ [] l
  | [] => le_rfl
  | e :: l => add_le_add (Real.log_le_log (by linarith [width_nonneg (φ := φ) h (l ++ K) (φ e)]) (by
      have := width_less (φ := φ) h ((List.Sublist.refl l).append (List.nil_sublist K)) (φ e); linarith)) (gain_less h K l)

lemma gain_det (h : 0 < lam) : ∀ l : List E, gain lam φ [] l + Real.log (info lam φ ([] : List E)).det = Real.log (info lam φ l).det
  | [] => by simp [gain]
  | e :: l => by
    have h3 := gain_det h l
    have hP := (info_pos (φ := φ) h l).inv
    have h4 := Gaussian.logdet_step (φ := φ e) one_pos hP
    have h5 : (Belief.stepP 1 (φ e) (info lam φ l)⁻¹)⁻¹ = info lam φ (e :: l) := by
      rw [Belief.stepP_inv one_pos hP, nonsing_inv_nonsing_inv _ (info_pos h l).det_pos.ne'.isUnit, inv_one, one_smul]; rfl
    have h6 : Real.log (Belief.stepP 1 (φ e) (info lam φ l)⁻¹).det = - Real.log (info lam φ (e :: l)).det := by
      rw [← h5, det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv, neg_neg]
    rw [h6, det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv, div_one] at h4
    rw [gain, List.append_nil]; unfold width; linarith

/-- **What can be learnt of the promising part**, whatever the record held before: `p` directions `J` in which its acts are of squared size up to `L`, at most `τ` outside them. -/
theorem gain_few (h : 0 < lam) {L τ : ℝ} (hL : 0 ≤ L) (J : Finset k) (hJ : J.Nonempty) (K l : List E) (h1 : ∀ e ∈ l, ∑ i ∈ J, φ e i ^ 2 ≤ L) (h2 : ∀ e ∈ l, ∑ i ∈ Jᶜ, φ e i ^ 2 ≤ τ) :
    gain lam φ K l ≤ J.card * Real.log (1 + l.length * L / (J.card * lam)) + l.length * (τ / lam) := by
  refine (gain_less h K l).trans ?_
  have hp : (0:ℝ) < J.card := by exact_mod_cast hJ.card_pos
  set z : ℝ := 1 + l.length * L / (J.card * lam) with hz
  have hz0 : 0 < z := by positivity
  set w : k → ℝ := fun i => lam * if i ∈ J then z else 1 with hw
  have hw0 : ∀ i, 0 < w i := fun i => by simp only [hw]; split_ifs; exacts [mul_pos h hz0, mul_pos h one_pos]
  have hC : (diagonal w).PosDef := posDef_diagonal_iff.2 hw0
  have hinv : (diagonal w)⁻¹ = diagonal fun i => (w i)⁻¹ := inv_eq_left_inv (by rw [diagonal_mul_diagonal, ← diagonal_one]; congr 1; ext i; exact inv_mul_cancel₀ (hw0 i).ne')
  have split : ∀ g : k → ℝ, ∑ i, g i = ∑ i ∈ J, g i + ∑ i ∈ Jᶜ, g i := fun g => (Finset.sum_add_sum_compl J g).symm
  have a1 : ∀ i ∈ J, w i = lam * z := fun i hi => by simp only [hw, ite_eq_left hi]
  have a2 : ∀ i ∈ Jᶜ, w i = lam := fun i hi => by simp only [hw, ite_eq_right (Finset.mem_compl.1 hi), mul_one]
  have hc : ((Jᶜ.card : ℕ) : ℝ) = Fintype.card k - J.card := by rw [Finset.card_compl, Nat.cast_sub (Finset.card_le_univ J)]
  have h3 := det_two (info_pos (φ := φ) h l) hC
  have h4 : ∀ l : List E, (∀ e ∈ l, ∑ i ∈ J, φ e i ^ 2 ≤ L) → (∀ e ∈ l, ∑ i ∈ Jᶜ, φ e i ^ 2 ≤ τ) → ((diagonal w)⁻¹ * info lam φ l).trace ≤ J.card / z + (Fintype.card k - J.card) + l.length * (L / (lam * z) + τ / lam) := fun l => by
    induction l with
    | nil =>
      intro _ _
      rw [info, Matrix.mul_smul, Matrix.mul_one, trace_smul, hinv, trace_diagonal, split, Finset.sum_congr rfl fun i hi => by rw [a1 i hi], Finset.sum_congr (s₁ := Jᶜ) rfl fun i hi => by rw [a2 i hi]]
      simp only [Finset.sum_const, nsmul_eq_mul, smul_eq_mul, hc, List.length_nil, Nat.cast_zero, zero_mul, add_zero]
      refine le_of_eq ?_; field_simp
    | cons e l ih =>
      intro g1 g2
      have b1 := ih (fun x hx => g1 x (List.mem_cons_of_mem _ hx)) fun x hx => g2 x (List.mem_cons_of_mem _ hx)
      have b2 : φ e ⬝ᵥ (diagonal w)⁻¹ *ᵥ φ e ≤ L / (lam * z) + τ / lam := by
        rw [hinv, mulVec_diagonal_dot, split, Finset.sum_congr rfl fun i hi => by rw [a1 i hi], Finset.sum_congr (s₁ := Jᶜ) rfl fun i hi => by rw [a2 i hi], ← Finset.mul_sum, ← Finset.mul_sum, div_eq_inv_mul, div_eq_inv_mul]
        exact add_le_add (mul_le_mul_of_nonneg_left (g1 e List.mem_cons_self) (by positivity)) (mul_le_mul_of_nonneg_left (g2 e List.mem_cons_self) (by positivity))
      rw [info, Matrix.mul_add, trace_add, mul_vecMulVec, trace_vecMulVec, dotProduct_comm, List.length_cons]; push_cast; linarith
  have h5 := h4 l h1 h2
  have h6 : Real.log (diagonal w).det = Real.log (info lam φ ([] : List E)).det + J.card * Real.log z := by
    rw [det_diagonal, Real.log_prod fun i _ => (hw0 i).ne', split, Finset.sum_congr rfl fun i hi => by rw [a1 i hi], Finset.sum_congr (s₁ := Jᶜ) rfl fun i hi => by rw [a2 i hi], info, det_smul, det_one, mul_one, Real.log_pow, Real.log_mul h.ne' hz0.ne']
    simp only [Finset.sum_const, nsmul_eq_mul, hc]; ring
  have h7 : (J.card : ℝ) / z + l.length * (L / (lam * z)) = J.card := by
    have : (J.card : ℝ) * z = J.card + l.length * L / lam := by rw [hz]; field_simp
    field_simp at this ⊢; linarith
  have h8 := gain_det (φ := φ) h l
  rw [h6] at h3; rw [mul_add] at h5; linarith

end Volume

/-! ### A life that hopes by what its memory reads -/

section Life
variable {S A k : Type*} [Fintype A] [Nonempty A] [Fintype k] [DecidableEq k] {f : S → A → S} {r : S → A → ℝ} {H : ℝ}

/-- How a learner hopes. `rd K V s a` is what it reads from the record `K` for "pay of `a` in `s` and the worth `V` of where it leads". `β` times the width and `ζ` are added. `cap n s a` is what was known before the life began: with `n` acts left after it, `a` in `s` is worth no more. `trim` may lower the outcome, and says how. -/
structure Way (S A k : Type*) where
  lam : ℝ
  φ : S × A → k → ℝ
  β : ℝ
  ζ : ℝ
  rd : List (S × A) → (S → ℝ) → S → A → ℝ
  cap : ℕ → S → A → ℝ
  trim : ℕ → (S → ℝ) → S → ℝ

variable (W : Way S A k)

/-- What is hoped of `a` in `s` if `n` acts are left after it and their worth is `V`. -/
noncomputable def Way.q (K : List (S × A)) (n : ℕ) (V : S → ℝ) (s : S) (a : A) : ℝ := min (W.cap n s a) (W.rd K V s a + W.β * √(width W.lam W.φ K (W.φ (s, a))) + W.ζ)

noncomputable def Way.top (K : List (S × A)) (n : ℕ) (V : S → ℝ) (s : S) : ℝ := Finset.univ.sup' Finset.univ_nonempty (W.q K n V s)

/-- What is hoped of `n` acts, by the record `K`. -/
noncomputable def Way.hope (W : Way S A k) (K : List (S × A)) : ℕ → S → ℝ
  | 0 => fun _ => 0
  | n + 1 => W.trim (n + 1) (W.top K n (W.hope K n))

/-- The acts of a trip, the pay of it, and how much worse, by the learner's own hope, each act was than the best one it could have read off its record. -/
def lived (f : S → A → S) (act : ℕ → S → A) : ℕ → S → List (S × A)
  | 0, _ => []
  | n + 1, s => (s, act n s) :: lived f act n (f s (act n s))

def paid (f : S → A → S) (r : S → A → ℝ) (act : ℕ → S → A) : ℕ → S → ℝ
  | 0, _ => 0
  | n + 1, s => r s (act n s) + paid f r act n (f s (act n s))

noncomputable def Way.lag (W : Way S A k) (f : S → A → S) (K : List (S × A)) (act : ℕ → S → A) : ℕ → S → ℝ
  | 0, _ => 0
  | n + 1, s => W.top K n (W.hope K n) s - W.q K n (W.hope K n) s (act n s) + W.lag f K act n (f s (act n s))

/-- The record before trip `j`: every act lived is written. -/
def before (f : S → A → S) (act : ℕ → ℕ → S → A) (T : ℕ) (s₀ : ℕ → S) (K : List (S × A)) : ℕ → List (S × A)
  | 0 => K
  | j + 1 => (lived f (act j) T (s₀ j)).reverse ++ before f act T s₀ K j

/-- All that was lived in `E` trips. -/
def whole (f : S → A → S) (act : ℕ → ℕ → S → A) (T : ℕ) (s₀ : ℕ → S) : ℕ → List (S × A)
  | 0 => []
  | j + 1 => (lived f (act j) T (s₀ j)).reverse ++ whole f act T s₀ j

lemma lived_length (act : ℕ → S → A) : ∀ (n : ℕ) (s : S), (lived f act n s).length = n
  | 0, _ => rfl
  | n + 1, s => by rw [lived, List.length_cons, lived_length act n]

lemma whole_length (act : ℕ → ℕ → S → A) (T : ℕ) (s₀ : ℕ → S) : ∀ E : ℕ, (whole f act T s₀ E).length = E * T
  | 0 => by simp [whole]
  | E + 1 => by rw [whole, List.length_append, List.length_reverse, lived_length, whole_length act T s₀ E]; ring

lemma before_eq (act : ℕ → ℕ → S → A) (T : ℕ) (s₀ : ℕ → S) (K : List (S × A)) : ∀ j : ℕ, before f act T s₀ K j = whole f act T s₀ j ++ K
  | 0 => rfl
  | j + 1 => by rw [before, whole, before_eq act T s₀ K j, List.append_assoc]

variable {W}

lemma lag_nonneg (K : List (S × A)) (act : ℕ → S → A) : ∀ (n : ℕ) (s : S), 0 ≤ W.lag f K act n s
  | 0, _ => le_rfl
  | n + 1, s => add_nonneg (sub_nonneg.2 (Finset.le_sup' (W.q K n (W.hope K n) s) (Finset.mem_univ _))) (lag_nonneg K act n _)

/-- With nothing to doubt and nothing trimmed, hope is the truth and **the whole loss is lag**. -/
theorem all_lag {K : List (S × A)} (h1 : ∀ n s a, W.q K n (best f r n) s a = r s a + best f r n (f s a)) (h2 : ∀ n V, W.trim n V = V) (act : ℕ → S → A) : ∀ (n : ℕ) (s : S),
    W.hope K n = best f r n ∧ best f r n s - paid f r act n s = W.lag f K act n s
  | 0, s => ⟨rfl, by simp [best, paid, Way.lag]⟩
  | n + 1, s => by
    obtain ⟨e1, e2⟩ := all_lag h1 h2 act n (f s (act n s))
    have e3 : W.top K n (best f r n) = best f r (n + 1) := funext fun s => Finset.sup'_congr _ rfl fun a _ => h1 n s a
    exact ⟨by rw [Way.hope, h2, e1, e3], by rw [paid, Way.lag, e1, e3, h1, ← e2]; ring⟩

/-- What the reading of record `K` must keep over the `T` acts of a trip: right up to `β` widths and `ζ` for the hopes that arise, and what is trimmed off lies between the truth and what was read. -/
structure Right (W : Way S A k) (f : S → A → S) (r : S → A → ℝ) (T : ℕ) (K : List (S × A)) : Prop where
  cap : ∀ n < T, ∀ s a, r s a + best f r n (f s a) ≤ W.cap n s a
  err : ∀ n < T, (∀ s, best f r n s ≤ W.hope K n s) → ∀ s a, |W.rd K (W.hope K n) s a - (r s a + W.hope K n (f s a))| ≤ W.β * √(width W.lam W.φ K (W.φ (s, a))) + W.ζ
  trim : ∀ n < T, (∀ s, best f r (n + 1) s ≤ W.top K n (W.hope K n) s) → ∀ s, best f r (n + 1) s ≤ W.hope K (n + 1) s ∧ W.hope K (n + 1) s ≤ W.top K n (W.hope K n) s

lemma good {T : ℕ} {K : List (S × A)} (R : Right W f r T K) : ∀ n, (n ≤ T → ∀ s, best f r n s ≤ W.hope K n s) ∧ (n < T → ∀ s, best f r (n + 1) s ≤ W.top K n (W.hope K n) s) := by
  have step : ∀ n < T, (∀ s, best f r n s ≤ W.hope K n s) → ∀ s, best f r (n + 1) s ≤ W.top K n (W.hope K n) s := fun n ht hn s => Finset.sup'_le _ _ fun a _ => by
    refine le_trans ?_ (Finset.le_sup' (W.q K n (W.hope K n) s) (Finset.mem_univ a))
    have h1 := (abs_le.1 (R.err n ht hn s a)).1
    have h2 := hn (f s a)
    exact le_min (R.cap n ht s a) (by linarith)
  intro n
  induction n with
  | zero => exact ⟨fun _ _ => le_rfl, fun h => step 0 h fun _ => le_rfl⟩
  | succ n ih =>
    have h := fun (ht : n + 1 ≤ T) s => (R.trim n ht (ih.2 ht) s).1
    exact ⟨h, fun ht => step (n + 1) ht (h ht.le)⟩

/-- **What a trip pays is what was hoped, less its widths, its misfit and its lag.** -/
lemma trip {T : ℕ} {K : List (S × A)} (R : Right W f r T K) (act : ℕ → S → A) : ∀ (n : ℕ) (s : S), n ≤ T →
    W.hope K n s ≤ paid f r act n s + 2 * W.β * ((lived f act n s).map fun e => √(width W.lam W.φ K (W.φ e))).sum + n * (2 * W.ζ) + W.lag f K act n s
  | 0, s, _ => by simp [Way.hope, paid, lived, Way.lag]
  | n + 1, s, ht => by
    have h1 := (R.trim n ht ((good R n).2 ht) s).2
    have h2 := (abs_le.1 (R.err n ht ((good R n).1 (Nat.le_of_succ_le ht)) s (act n s))).2
    have h3 := trip R act n (f s (act n s)) (Nat.le_of_succ_le ht)
    have h4 : W.q K n (W.hope K n) s (act n s) ≤ W.rd K (W.hope K n) s (act n s) + W.β * √(width W.lam W.φ K (W.φ (s, act n s))) + W.ζ := min_le_right _ _
    rw [paid, lived, Way.lag, List.map_cons, List.sum_cons, mul_add]; push_cast; linarith

/-- **Without lag no act is lived that wasn't promising at the start**: one that, by what was known before the life, may be as good as the best. So the `p` directions of `life_few` need only hold the promising acts. -/
theorem stays {T : ℕ} {K : List (S × A)} (R : Right W f r T K) (act : ℕ → S → A) : ∀ (n : ℕ) (s : S), n ≤ T → W.lag f K act n s = 0 → ∀ e ∈ lived f act n s, ∃ m < n, best f r (m + 1) e.1 ≤ W.cap m e.1 e.2
  | 0, _, _, _, e, he => by simp [lived] at he
  | n + 1, s, ht, h, e, he => by
    have h1 := lag_nonneg (W := W) (f := f) K act n (f s (act n s))
    have h2 : W.q K n (W.hope K n) s (act n s) ≤ W.top K n (W.hope K n) s := Finset.le_sup' (W.q K n (W.hope K n) s) (Finset.mem_univ _)
    rw [Way.lag] at h
    rcases List.mem_cons.1 he with rfl | he
    · refine ⟨n, n.lt_succ_self, ((good R n).2 ht s).trans (le_trans (b := W.q K n (W.hope K n) s (act n s)) (by linarith) (min_le_left _ _))⟩
    · obtain ⟨m, hm, h3⟩ := stays R act n _ (Nat.le_of_succ_le ht) (by linarith) e he
      exact ⟨m, hm.trans n.lt_succ_self, h3⟩

lemma two_sqrt {L a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (h : ∀ x : ℝ, 0 < x → L ≤ a / x + b * x) : L ≤ 2 * √(a * b) := by
  rcases ha.eq_or_lt with rfl | ha
  · rw [zero_mul, Real.sqrt_zero, mul_zero]
    refine le_of_forall_pos_le_add fun ε hε => ?_
    have h1 := h (ε / (b + 1)) (by positivity)
    have h2 : b * (ε / (b + 1)) ≤ ε := by rw [← mul_div_assoc, div_le_iff₀ (by linarith)]; nlinarith
    rw [zero_div] at h1; linarith
  rcases hb.eq_or_lt with rfl | hb
  · rw [mul_zero, Real.sqrt_zero, mul_zero]
    refine le_of_forall_pos_le_add fun ε hε => ?_
    have h1 := h (a / ε) (by positivity)
    rw [div_div_cancel₀ ha.ne'] at h1; linarith
  · have h1 := h (√(a / b)) (by positivity)
    have h2 : √(a / b) ^ 2 = a / b := Real.sq_sqrt (by positivity)
    have h3 : a / √(a / b) = b * √(a / b) := by rw [div_eq_iff (by positivity), mul_assoc, ← pow_two, h2]; field_simp
    have h4 : √(a * b) = b * √(a / b) := by
      rw [show a * b = b ^ 2 * (a / b) by field_simp, Real.sqrt_mul (by positivity), Real.sqrt_sq hb.le]
    linarith

lemma sum_sqrt {E : Type*} (w : E → ℝ) (hw : ∀ e, 0 ≤ w e) {x : ℝ} (hx : 0 < x) : ∀ l : List E, 2 * (l.map fun e => √(w e)).sum ≤ (l.map w).sum / x + l.length * x
  | [] => by simp
  | e :: l => by
    have b1 := Real.sq_sqrt (hw e)
    have b2 : 2 * √(w e) ≤ √(w e) ^ 2 / x + x := by
      have : √(w e) ^ 2 / x + x - 2 * √(w e) = (√(w e) - x) ^ 2 / x := by field_simp; ring
      rw [← sub_nonneg, this]; positivity
    have b3 : (((l.length:ℝ) + 1) * x) = l.length * x + x := by ring
    rw [b1] at b2
    rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, List.length_cons, add_div]; push_cast
    rw [b3, mul_add]; linarith [sum_sqrt w hw hx l]

/-- **One trip, split.** Whatever the learner did: what a trip lacks is at most what the trip taught (`gain`, read off the record alone), what the features can't hold, and the lag (read off the record and the learner's hope alone). A trip that taught little and had a perfect reader's acts can't have lacked much. -/
theorem split {T : ℕ} {K : List (S × A)} (R : Right W f r T K) (hl : 0 < W.lam) (hβ0 : 0 ≤ W.β) (act : ℕ → S → A) (s : S) :
    best f r T s - paid f r act T s ≤ 2 * W.β * √(T * (Real.exp (gain W.lam W.φ K (lived f act T s).reverse) - 1)) + T * (2 * W.ζ) + W.lag f K act T s := by
  have h1 := trip R act T s le_rfl
  have h2 := (good R T).1 le_rfl s
  have h3 := (widths (φ := W.φ) hl K (lived f act T s).reverse).1
  rw [List.map_reverse, List.sum_reverse] at h3
  set G := Real.exp (gain W.lam W.φ K (lived f act T s).reverse) - 1
  have w0 : 0 ≤ ((lived f act T s).map fun e => width W.lam W.φ K (W.φ e)).sum := List.sum_nonneg fun x hx => by
    obtain ⟨e, _, rfl⟩ := List.mem_map.1 hx; exact width_nonneg hl _ _
  have h4 := two_sqrt (L := 2 * ((lived f act T s).map fun e => √(width W.lam W.φ K (W.φ e))).sum) (a := G) (b := T) (by linarith) (Nat.cast_nonneg T) fun x hx => by
    have := sum_sqrt (fun e => width W.lam W.φ K (W.φ e)) (fun e => width_nonneg hl _ _) hx (lived f act T s)
    rw [lived_length] at this
    exact this.trans (add_le_add_left (div_le_div_of_nonneg_right (by linarith) hx.le) _)
  have h5 := mul_le_mul_of_nonneg_left h4 hβ0
  rw [mul_comm (T:ℝ) G]; linarith

/-- There is a learner with no lag: it needs nothing but its record. -/
theorem no_lag (W : Way S A k) (f : S → A → S) (T : ℕ) (s₀ : ℕ → S) (K : List (S × A)) : ∃ act : ℕ → ℕ → S → A, ∀ j, W.lag f (before f act T s₀ K j) (act j) T (s₀ j) = 0 := by
  choose pick hp using fun (K : List (S × A)) (n : ℕ) (s : S) => Finset.exists_mem_eq_sup' (Finset.univ_nonempty (α := A)) (W.q K n (W.hope K n) s)
  let R : ℕ → List (S × A) := fun j => Nat.rec K (fun j R => (lived f (pick R) T (s₀ j)).reverse ++ R) j
  have hR : ∀ j, before f (fun j => pick (R j)) T s₀ K j = R j := fun j => by
    induction j with
    | zero => rfl
    | succ j ih => rw [before, ih]
  have h0 : ∀ K n s, W.lag f K (pick K) n s = 0 := fun K n => by
    induction n with
    | zero => exact fun _ => rfl
    | succ n ih => exact fun s => by rw [Way.lag, ih, add_zero, sub_eq_zero]; exact (hp K n s).2
  exact ⟨fun j => pick (R j), fun j => by rw [hR]; exact h0 _ _ _⟩

/-- **One life of a learner whose memory errs.** `E` trips of `T` acts. The learner may do anything (`act`). By its record it hopes as in `Way`, and the reading is right up to `β` widths and `ζ`. `Γ` is what the whole life adds to the record. Then against the best that knows the world it loses at most: what living must supply, `T H Γ / c + 2 β √(E T Γ (exp c - 1) / c)` for any `c > 0`; what the features can't hold, `2 ζ` an act; and its own lag. -/
theorem life {c β ζ : ℝ} (hc : 0 < c) (hl : 0 < W.lam) (hβ : W.β = β) (hβ0 : 0 ≤ β) (hζ : W.ζ = ζ) (hζ0 : 0 ≤ ζ) (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) (act : ℕ → ℕ → S → A) (T : ℕ) (s₀ : ℕ → S) (K : List (S × A)) (E : ℕ)
    (R : ∀ j < E, Right W f r T (before f act T s₀ K j)) :
    ∑ j ∈ Finset.range E, (best f r T (s₀ j) - paid f r (act j) T (s₀ j)) ≤
      (T * H * (gain W.lam W.φ K (whole f act T s₀ E) / c) + 2 * β * √(E * T * (gain W.lam W.φ K (whole f act T s₀ E) * ((Real.exp c - 1) / c)))) + E * T * (2 * ζ) + ∑ j ∈ Finset.range E, W.lag f (before f act T s₀ K j) (act j) T (s₀ j) := by
  have hH : 0 ≤ H := (h (s₀ 0) (Classical.arbitrary A)).1.trans (h (s₀ 0) _).2
  set B := before f act T s₀ K
  set g : ℕ → ℝ := fun j => gain W.lam W.φ (B j) (lived f (act j) T (s₀ j)).reverse with hg
  have g0 : ∀ j, 0 ≤ g j := fun j => gain_nonneg hl _ _
  set κ := (Real.exp c - 1) / c with hκ
  have hκ0 : 0 ≤ κ := div_nonneg (by linarith [Real.add_one_le_exp c]) hc.le
  have total : ∀ n, gain W.lam W.φ K (whole f act T s₀ n) = ∑ j ∈ Finset.range n, g j := fun n => by
    induction n with
    | zero => rfl
    | succ n ih => rw [whole, gain_append, ih, Finset.sum_range_succ, ← before_eq, add_comm]
  have pay0 : ∀ (act : ℕ → S → A) (n : ℕ) (s : S), 0 ≤ paid f r act n s := fun act n => by
    induction n with
    | zero => exact fun _ => le_rfl
    | succ n ih => exact fun s => add_nonneg (h _ _).1 (ih _)
  have one : ∀ x : ℝ, 0 < x → ∀ j ∈ Finset.range E, best f r T (s₀ j) - paid f r (act j) T (s₀ j) ≤ T * H * (g j / c) + β * (κ * g j / x + T * x) + T * (2 * ζ) + W.lag f (B j) (act j) T (s₀ j) := fun x hx j hj => by
    have l0 := lag_nonneg (W := W) (f := f) (B j) (act j) T (s₀ j)
    have z0 : 0 ≤ (T:ℝ) * (2 * ζ) := by positivity
    rcases lt_or_ge c (g j) with h1 | h1
    · have h2 : best f r T (s₀ j) ≤ T * H := by rw [best_eq fun s a => (h s a).2]; exact hope_le _ hH T _
      have h3 : (T:ℝ) * H * 1 ≤ T * H * (g j / c) := mul_le_mul_of_nonneg_left ((one_le_div hc).2 h1.le) (by positivity)
      have h4 : 0 ≤ β * (κ * g j / x + T * x) := mul_nonneg hβ0 (add_nonneg (div_nonneg (mul_nonneg hκ0 (g0 j)) hx.le) (by positivity))
      linarith [pay0 (act j) T (s₀ j)]
    · have h2 := trip (R j (Finset.mem_range.1 hj)) (act j) T (s₀ j) le_rfl
      have h3 := (good (R j (Finset.mem_range.1 hj)) T).1 le_rfl (s₀ j)
      have h4 := (widths (φ := W.φ) hl (B j) (lived f (act j) T (s₀ j)).reverse).1
      rw [List.map_reverse, List.sum_reverse] at h4
      have h5 : Real.exp (g j) - 1 ≤ κ * g j := by
        have a1 := convexOn_exp.2 (Set.mem_univ 0) (Set.mem_univ c) (sub_nonneg.2 ((div_le_one hc).2 h1)) (div_nonneg (g0 j) hc.le) (by ring)
        simp only [smul_eq_mul, mul_zero, zero_add, Real.exp_zero, mul_one] at a1
        rw [div_mul_cancel₀ _ hc.ne'] at a1
        have : κ * g j = g j / c * Real.exp c - g j / c := by rw [hκ]; ring
        linarith
      have h7 := sum_sqrt (fun e => width W.lam W.φ (B j) (W.φ e)) (fun e => width_nonneg hl _ _) hx (lived f (act j) T (s₀ j))
      rw [lived_length] at h7
      have h8 : ((lived f (act j) T (s₀ j)).map fun e => width W.lam W.φ (B j) (W.φ e)).sum / x ≤ κ * g j / x := div_le_div_of_nonneg_right (by linarith) hx.le
      have h9 := mul_le_mul_of_nonneg_left (h7.trans (add_le_add_left h8 _)) hβ0
      have h10 : 0 ≤ (T:ℝ) * H * (g j / c) := by have := g0 j; positivity
      rw [hβ, hζ] at h2; linarith
  rw [total E]
  set G := ∑ j ∈ Finset.range E, g j with hG
  have G0 : 0 ≤ G := Finset.sum_nonneg fun j _ => g0 j
  have key := two_sqrt (L := ∑ j ∈ Finset.range E, (best f r T (s₀ j) - paid f r (act j) T (s₀ j)) - T * H * (G / c) - E * T * (2 * ζ) - ∑ j ∈ Finset.range E, W.lag f (B j) (act j) T (s₀ j))
    (a := β * (κ * G)) (b := β * (E * T)) (by positivity) (by positivity) fun x hx => by
      have := Finset.sum_le_sum (one x hx)
      simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div, Finset.sum_const, Finset.card_range, nsmul_eq_mul] at this
      rw [← hG] at this
      have e : β * (κ * G) / x + β * (E * T) * x = β * (κ * G / x + E * (T * x)) := by ring
      rw [e]; linarith
  have e : √(β * (κ * G) * (β * (E * T))) = β * √(E * T * (G * κ)) := by
    rw [show β * (κ * G) * (β * (E * T)) = β ^ 2 * (E * T * (G * κ)) by ring, Real.sqrt_mul (by positivity), Real.sqrt_sq hβ0]
  rw [e] at key; linarith


/-- `life`, with what the life can add put in numbers: the acts lived stay in `p` directions `J` up to `τ`, and their squared size there is up to `L`. -/
theorem life_few {c β ζ L τ : ℝ} (hc : 0 < c) (hl : 0 < W.lam) (hβ : W.β = β) (hβ0 : 0 ≤ β) (hζ : W.ζ = ζ) (hζ0 : 0 ≤ ζ) (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) (act : ℕ → ℕ → S → A) (T : ℕ) (s₀ : ℕ → S) (K : List (S × A)) (E : ℕ)
    (R : ∀ j < E, Right W f r T (before f act T s₀ K j)) (hL : 0 ≤ L) (J : Finset k) (hJ : J.Nonempty) (h1 : ∀ e ∈ whole f act T s₀ E, ∑ i ∈ J, W.φ e i ^ 2 ≤ L) (h2 : ∀ e ∈ whole f act T s₀ E, ∑ i ∈ Jᶜ, W.φ e i ^ 2 ≤ τ) :
    let N : ℝ := E * T
    let Γ := J.card * Real.log (1 + N * L / (J.card * W.lam)) + N * (τ / W.lam)
    ∑ j ∈ Finset.range E, (best f r T (s₀ j) - paid f r (act j) T (s₀ j)) ≤
      (T * H * (Γ / c) + 2 * β * √(N * (Γ * ((Real.exp c - 1) / c)))) + N * (2 * ζ) + ∑ j ∈ Finset.range E, W.lag f (before f act T s₀ K j) (act j) T (s₀ j) := by
  intro N Γ
  have hH : 0 ≤ H := (h (s₀ 0) (Classical.arbitrary A)).1.trans (h (s₀ 0) _).2
  have g := gain_few hl hL J hJ K _ h1 h2
  have e : ((whole f act T s₀ E).length : ℝ) = N := by rw [whole_length]; push_cast; rfl
  rw [e] at g
  have k0 : 0 ≤ (Real.exp c - 1) / c := div_nonneg (by linarith [Real.add_one_le_exp c]) hc.le
  refine (life hc hl hβ hβ0 hζ hζ0 h act T s₀ K E R).trans ?_
  gcongr

end Life

/-! ### Two memories that keep it -/

section Memory
variable {S A k E : Type*} [Fintype k] [DecidableEq k] {lam ρ : ℝ} {φ : E → k → ℝ}

/-- What a linear memory has summed up of the shown values: `y e`, plus noise `η t` at the `t`-th write. -/
def told (φ : E → k → ℝ) (η : ℕ → ℝ) (y : E → ℝ) : List E → k → ℝ
  | [] => 0
  | e :: K => (y e + η K.length) • φ e + told φ η y K

/-- What it reads at `x`. -/
noncomputable def reads (lam : ℝ) (φ : E → k → ℝ) (η : ℕ → ℝ) (y : E → ℝ) (K : List E) (x : k → ℝ) : ℝ := x ⬝ᵥ (info lam φ K)⁻¹ *ᵥ told φ η y K

/-- The noise alone is read as at most `ρ` widths. `quiet` says how likely that is. -/
def Quiet (lam ρ : ℝ) (φ : E → k → ℝ) (η : ℕ → ℝ) (K : List E) : Prop := ∀ x, |reads lam φ η 0 K x| ≤ ρ * √(width lam φ K x)

lemma told_split (η : ℕ → ℝ) (y : E → ℝ) : ∀ K : List E, told φ η y K = (K.map fun e => y e • φ e).sum + told φ η 0 K
  | [] => by simp [told]
  | e :: K => by rw [told, told, told_split η y K, List.map_cons, List.sum_cons, Pi.zero_apply, zero_add, add_smul]; abel

lemma reads_split (η : ℕ → ℝ) (y : E → ℝ) (K : List E) (x : k → ℝ) : reads lam φ η y K x = x ⬝ᵥ (info lam φ K)⁻¹ *ᵥ (K.map fun e => y e • φ e).sum + reads lam φ η 0 K x := by
  rw [reads, reads, told_split, mulVec_add, dotProduct_add]

/-- **A reading errs by its width**, times what the misfits of all acts written and the noise come to. -/
lemma read (h : 0 < lam) {η : ℕ → ℝ} {y : E → ℝ} {θ : k → ℝ} {b ζ : ℝ} {n : ℕ} {K : List E} (hK : K.length ≤ n) (hq : Quiet lam ρ φ η K) (hθ : θ ⬝ᵥ θ ≤ b) (hy : ∀ e, |y e - φ e ⬝ᵥ θ| ≤ ζ) (x : k → ℝ) :
    |reads lam φ η y K x - x ⬝ᵥ θ| ≤ (√(lam * b + n * ζ ^ 2) + ρ) * √(width lam φ K x) := by
  have h1 := misfit (φ := φ) h θ (fun e => y e - φ e ⬝ᵥ θ) K x
  simp only [add_sub_cancel] at h1
  have h2 : ∀ K : List E, (K.map fun e => (y e - φ e ⬝ᵥ θ) ^ 2).sum ≤ K.length * ζ ^ 2 := fun K => by
    induction K with
    | nil => simp
    | cons e K ih =>
      have := sq_le_sq' (abs_le.1 (hy e)).1 (abs_le.1 (hy e)).2
      rw [List.map_cons, List.sum_cons, List.length_cons]; push_cast; linarith
  have h3 : (K.length : ℝ) * ζ ^ 2 ≤ n * ζ ^ 2 := mul_le_mul_of_nonneg_right (by exact_mod_cast hK) (sq_nonneg _)
  have h4 := Real.abs_le_sqrt (h1.trans (mul_le_mul_of_nonneg_left (add_le_add (mul_le_mul_of_nonneg_left hθ h.le) ((h2 K).trans h3)) (width_nonneg h K x)))
  rw [Real.sqrt_mul (width_nonneg h K x)] at h4
  have h5 := hq x
  rw [reads_split, add_sub_right_comm, add_mul]
  exact (abs_add_le _ _).trans (add_le_add (h4.trans_eq (mul_comm _ _)) h5)

/-- The same for an outcome in space, read coordinate by coordinate. The error grows with the length of the misfit, not with the number of coordinates. -/
lemma read_out {ι : Type*} [Fintype ι] (h : 0 < lam) {y : E → EuclideanSpace ℝ ι} {Θ : ι → k → ℝ} {b ζ : ℝ} {n : ℕ} {K : List E} (hK : K.length ≤ n) (hθ : ∑ i, Θ i ⬝ᵥ Θ i ≤ b) (hy : ∀ e, ∑ i, (y e i - φ e ⬝ᵥ Θ i) ^ 2 ≤ ζ ^ 2) (hζ : 0 ≤ ζ) (e : E) :
    dist (WithLp.toLp 2 fun i => reads lam φ 0 (fun e => y e i) K (φ e)) (y e) ≤ √(lam * b + n * ζ ^ 2) * √(width lam φ K (φ e)) + ζ := by
  have h1 : ∀ i, (reads lam φ 0 (fun e => y e i) K (φ e) - φ e ⬝ᵥ Θ i) ^ 2 ≤ width lam φ K (φ e) * (lam * (Θ i ⬝ᵥ Θ i) + (K.map fun e => (y e i - φ e ⬝ᵥ Θ i) ^ 2).sum) := fun i => by
    have h1 := misfit (φ := φ) h (Θ i) (fun e => y e i - φ e ⬝ᵥ Θ i) K (φ e)
    simp only [add_sub_cancel] at h1
    have z : ∀ K : List E, told φ 0 (0 : E → ℝ) K = 0 := fun K => by
      induction K with
      | nil => rfl
      | cons e K ih => simp [told, ih]
    have z1 : reads lam φ 0 (0 : E → ℝ) K (φ e) = 0 := by unfold reads; rw [z, mulVec_zero, dotProduct_zero]
    rw [reads_split, z1, add_zero]; exact h1
  have h2 : ∀ K : List E, ∑ i, (K.map fun e => (y e i - φ e ⬝ᵥ Θ i) ^ 2).sum ≤ K.length * ζ ^ 2 := fun K => by
    induction K with
    | nil => simp
    | cons e K ih =>
      simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, List.length_cons]; push_cast; linarith [hy e]
  have h3 : (K.length : ℝ) * ζ ^ 2 ≤ n * ζ ^ 2 := mul_le_mul_of_nonneg_right (by exact_mod_cast hK) (sq_nonneg _)
  have h4 : ∑ i, (reads lam φ 0 (fun e => y e i) K (φ e) - φ e ⬝ᵥ Θ i) ^ 2 ≤ (lam * b + n * ζ ^ 2) * width lam φ K (φ e) := by
    refine (Finset.sum_le_sum fun i _ => h1 i).trans ?_
    rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, mul_comm]
    exact mul_le_mul_of_nonneg_right (add_le_add (mul_le_mul_of_nonneg_left hθ h.le) ((h2 K).trans h3)) (width_nonneg h K _)
  refine (dist_triangle _ (WithLp.toLp 2 fun i => φ e ⬝ᵥ Θ i) _).trans (add_le_add ?_ ?_)
  · rw [EuclideanSpace.dist_eq, ← Real.sqrt_mul' _ (width_nonneg h K _)]
    refine Real.sqrt_le_sqrt (le_trans (le_of_eq (Finset.sum_congr rfl fun i _ => ?_)) h4)
    rw [Real.dist_eq, sq_abs]
  · rw [dist_comm, EuclideanSpace.dist_eq]
    refine Real.sqrt_le_iff.2 ⟨hζ, le_trans (le_of_eq (Finset.sum_congr rfl fun i _ => ?_)) (hy e)⟩
    rw [Real.dist_eq, sq_abs]

variable [Fintype A] [Nonempty A] {H : ℝ}

lemma best_nonneg {f : S → A → S} {r : S → A → ℝ} (h : ∀ s a, 0 ≤ r s a) : ∀ (n : ℕ) (s : S), 0 ≤ best f r n s
  | 0, _ => le_rfl
  | n + 1, s => (add_nonneg (h s (Classical.arbitrary A)) (best_nonneg h n _)).trans (Finset.le_sup' (fun a => r s a + best f r n (f s a)) (Finset.mem_univ _))

/-- **Reading worth**, as a critic does: pay plus the hoped worth after it is regressed on the features, anew for every hope. -/
noncomputable def byWorth (lam β ζ : ℝ) (φ : S × A → k → ℝ) (η : ℕ → ℝ) (f : S → A → S) (r : S → A → ℝ) (cap : ℕ → S → A → ℝ) : Way S A k where
  lam := lam
  φ := φ
  β := β
  ζ := ζ
  rd K V s a := reads lam φ η (fun e => r e.1 e.2 + V (f e.1 e.2)) K (φ (s, a))
  cap := cap
  trim _ U := U

/-- It is right if, for every hope that arises from the record, pay plus hope is linear in the features up to `ζ`. -/
theorem worth_right {T : ℕ} (h : 0 < lam) {f : S → A → S} {r : S → A → ℝ} {η : ℕ → ℝ} {cap : ℕ → S → A → ℝ} {b ζ β : ℝ} {n : ℕ} {φ : S × A → k → ℝ} (hβ : β = √(lam * b + n * ζ ^ 2) + ρ) (hcap : ∀ m < T, ∀ s a, r s a + best f r m (f s a) ≤ cap m s a)
    {K : List (S × A)} (hK : K.length ≤ n) (hq : Quiet lam ρ φ η K)
    (lin : ∀ m < T, ∃ θ : k → ℝ, θ ⬝ᵥ θ ≤ b ∧ ∀ e : S × A, |r e.1 e.2 + (byWorth lam β ζ φ η f r cap).hope K m (f e.1 e.2) - φ e ⬝ᵥ θ| ≤ ζ) :
    Right (byWorth lam β ζ φ η f r cap) f r T K where
  err m ht _ s a := by
    obtain ⟨θ, h1, h2⟩ := lin m ht
    have h3 := read h hK hq h1 h2 (φ (s, a))
    rw [← hβ] at h3
    refine (abs_sub_le _ (φ (s, a) ⬝ᵥ θ) _).trans (add_le_add h3 ?_)
    rw [abs_sub_comm]; exact h2 (s, a)
  cap := hcap
  trim m _ hm s := ⟨hm s, le_rfl⟩

variable {ι : Type*} [Fintype ι]

/-- **Reading outcomes**: pay and the next state are regressed on the features, once, whatever is hoped; hope is looked up where the reading says the act leads. Hope is lowered until it is nowhere steeper than `Λ`. -/
noncomputable def byOutcome (lam β ζ Λ : ℝ) (φ : EuclideanSpace ℝ ι × A → k → ℝ) (η : ℕ → ℝ) (f : EuclideanSpace ℝ ι → A → EuclideanSpace ℝ ι) (r : EuclideanSpace ℝ ι → A → ℝ) (cap : ℕ → EuclideanSpace ℝ ι → A → ℝ) : Way (EuclideanSpace ℝ ι) A k where
  lam := lam
  φ := φ
  β := β
  ζ := ζ
  rd K V s a := reads lam φ η (fun e => r e.1 e.2) K (φ (s, a)) + V (WithLp.toLp 2 fun i => reads lam φ 0 (fun e => f e.1 e.2 i) K (φ (s, a)))
  cap := cap
  trim _ U s := ⨅ s', (max 0 (U s') + Λ * dist s s')

/-- It is right if pay and outcome are linear in the features up to `ζr` and `ζs`, and if the **true** best worth is nowhere steeper than `Λ`. Nothing is asked of the hopes. -/
theorem outcome_right {T : ℕ} (h : 0 < lam) {f : EuclideanSpace ℝ ι → A → EuclideanSpace ℝ ι} {r : EuclideanSpace ℝ ι → A → ℝ} {η : ℕ → ℝ} {cap : ℕ → EuclideanSpace ℝ ι → A → ℝ} {φ : EuclideanSpace ℝ ι × A → k → ℝ} {br bs ζr ζs Λ β ζ : ℝ} {n : ℕ}
    (hβ : β = √(lam * br + n * ζr ^ 2) + ρ + Λ * √(lam * bs + n * ζs ^ 2)) (hζ : ζ = ζr + Λ * ζs) (hr : ∀ s a, 0 ≤ r s a) (hcap : ∀ m s a, r s a + best f r m (f s a) ≤ cap m s a) (hΛ : 0 ≤ Λ) (even : ∀ m s s', best f r m s ≤ best f r m s' + Λ * dist s s')
    {θ : k → ℝ} (hθ : θ ⬝ᵥ θ ≤ br) (pay : ∀ e : EuclideanSpace ℝ ι × A, |r e.1 e.2 - φ e ⬝ᵥ θ| ≤ ζr) {Θ : ι → k → ℝ} (hΘ : ∑ i, Θ i ⬝ᵥ Θ i ≤ bs) (out : ∀ e : EuclideanSpace ℝ ι × A, ∑ i, (f e.1 e.2 i - φ e ⬝ᵥ Θ i) ^ 2 ≤ ζs ^ 2) (hζs : 0 ≤ ζs)
    {K : List (EuclideanSpace ℝ ι × A)} (hK : K.length ≤ n) (hq : Quiet lam ρ φ η K) : Right (byOutcome lam β ζ Λ φ η f r cap) f r T K := by
  set W := byOutcome lam β ζ Λ φ η f r cap with hW
  have below : ∀ (U : EuclideanSpace ℝ ι → ℝ) s, BddBelow (Set.range fun s' => max 0 (U s') + Λ * dist s s') := fun U s =>
    ⟨0, by rintro _ ⟨s', rfl⟩; exact add_nonneg (le_max_left _ _) (mul_nonneg hΛ dist_nonneg)⟩
  have flat : ∀ m s s', W.hope K m s ≤ W.hope K m s' + Λ * dist s s' := fun m s s' => by
    cases m with
    | zero => simpa [Way.hope] using mul_nonneg hΛ (dist_nonneg (x := s) (y := s'))
    | succ m =>
      rw [← sub_le_iff_le_add]
      refine le_ciInf fun x => ?_
      have h1 := ciInf_le (below (W.top K m (W.hope K m)) s) x
      have h2 := mul_le_mul_of_nonneg_left (dist_triangle s s' x) hΛ
      have h3 : W.hope K (m + 1) s = ⨅ x, (max 0 (W.top K m (W.hope K m) x) + Λ * dist s x) := rfl
      rw [h3]; linarith
  refine ⟨fun m _ => hcap m, fun m _ _ s a => ?_, fun m _ hm s => ⟨?_, ?_⟩⟩
  · have h1 := read (y := fun e : EuclideanSpace ℝ ι × A => r e.1 e.2) h hK hq hθ pay (φ (s, a))
    have h2 := read_out (y := fun e : EuclideanSpace ℝ ι × A => f e.1 e.2) h hK hΘ out hζs (s, a)
    set z : EuclideanSpace ℝ ι := WithLp.toLp 2 fun i => reads lam φ 0 (fun e : EuclideanSpace ℝ ι × A => f e.1 e.2 i) K (φ (s, a))
    have h3 : |W.hope K m z - W.hope K m (f s a)| ≤ Λ * dist z (f s a) := abs_sub_le_iff.2 ⟨by linarith [flat m z (f s a)], by have := flat m (f s a) z; rw [dist_comm] at this; linarith⟩
    have h4 := h3.trans (mul_le_mul_of_nonneg_left h2 hΛ)
    have h5 := pay (s, a)
    have e1 : W.rd K (W.hope K m) s a = reads lam φ η (fun e => r e.1 e.2) K (φ (s, a)) + W.hope K m z := rfl
    have e2 : W.β = β := rfl
    have e3 : W.ζ = ζ := rfl
    have e4 : width W.lam W.φ K (W.φ (s, a)) = width lam φ K (φ (s, a)) := rfl
    rw [e1, e2, e3, e4, hβ, hζ]
    rw [abs_le] at h1 h4 h5 ⊢
    constructor <;> linarith [h1.1, h1.2, h4.1, h4.2, h5.1, h5.2]
  · refine le_ciInf fun x => (even (m + 1) s x).trans (add_le_add_left ?_ _)
    exact (hm x).trans (le_max_right _ _)
  · refine (ciInf_le (below (W.top K m (W.hope K m)) s) s).trans ?_
    rw [dist_self, mul_zero, add_zero]
    exact max_le ((best_nonneg hr _ s).trans (hm s)) le_rfl

/-- A body in which differences of state die out (`q < 1`, and `Λ = l / (1 - q)`) has a best worth of slope `Λ`, however long the episode. So the premise `even` can be had. -/
lemma even_of_damped {f : EuclideanSpace ℝ ι → A → EuclideanSpace ℝ ι} {r : EuclideanSpace ℝ ι → A → ℝ} {l q Λ : ℝ} (hΛ : 0 ≤ Λ) (h1 : ∀ s s' a, r s a ≤ r s' a + l * dist s s') (h2 : ∀ s s' a, dist (f s a) (f s' a) ≤ q * dist s s') (h3 : l + q * Λ ≤ Λ) :
    ∀ m s s', best f r m s ≤ best f r m s' + Λ * dist s s'
  | 0, s, s' => by simpa [best] using mul_nonneg hΛ (dist_nonneg (x := s) (y := s'))
  | m + 1, s, s' => Finset.sup'_le _ _ fun a _ => by
    have g1 := even_of_damped hΛ h1 h2 h3 m (f s a) (f s' a)
    have g2 := mul_le_mul_of_nonneg_left (h2 s s' a) hΛ
    have g3 := mul_le_mul_of_nonneg_right h3 (dist_nonneg (x := s) (y := s'))
    have g4 : r s' a + best f r m (f s' a) ≤ best f r (m + 1) s' := Finset.le_sup' (fun a => r s' a + best f r m (f s' a)) (Finset.mem_univ a)
    linarith [h1 s s' a]

/-- **The one theorem.** A body whose pay and whose next state are linear in given features, up to `ζr` and `ζs` an act; shown pay is noisy; the best worth is nowhere steeper than `Λ`. The learner reads outcomes by least squares from all acts it lived and hopes for the reading plus `β` widths. The acts it lives stay in `p` directions `J` up to `τ`. Over `N = E T` acts it loses at most: for want of living, `T H Γ / c + 2 β √(N Γ (exp c - 1) / c)`; for want of features, `2 (ζr + Λ ζs)` an act; for not doing what its own record says, its lag. -/
theorem one_life {f : EuclideanSpace ℝ ι → A → EuclideanSpace ℝ ι} {r : EuclideanSpace ℝ ι → A → ℝ} {η : ℕ → ℝ} {cap : ℕ → EuclideanSpace ℝ ι → A → ℝ} {φ : EuclideanSpace ℝ ι × A → k → ℝ} {br bs ζr ζs Λ c L τ : ℝ}
    (h : 0 < lam) (hc : 0 < c) (hr : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) (hcap : ∀ m s a, r s a + best f r m (f s a) ≤ cap m s a) (hΛ : 0 ≤ Λ) (even : ∀ m s s', best f r m s ≤ best f r m s' + Λ * dist s s')
    {θ : k → ℝ} (hθ : θ ⬝ᵥ θ ≤ br) (hζr : 0 ≤ ζr) (pay : ∀ e : EuclideanSpace ℝ ι × A, |r e.1 e.2 - φ e ⬝ᵥ θ| ≤ ζr) {Θ : ι → k → ℝ} (hΘ : ∑ i, Θ i ⬝ᵥ Θ i ≤ bs) (hζs : 0 ≤ ζs) (out : ∀ e : EuclideanSpace ℝ ι × A, ∑ i, (f e.1 e.2 i - φ e ⬝ᵥ Θ i) ^ 2 ≤ ζs ^ 2)
    (act : ℕ → ℕ → EuclideanSpace ℝ ι → A) (T : ℕ) (s₀ : ℕ → EuclideanSpace ℝ ι) (E : ℕ) (hρ : 0 ≤ ρ) (quiet : ∀ j < E, Quiet lam ρ φ η (before f act T s₀ [] j))
    (hL : 0 ≤ L) (J : Finset k) (hJ : J.Nonempty) (h1 : ∀ e ∈ whole f act T s₀ E, ∑ i ∈ J, φ e i ^ 2 ≤ L) (h2 : ∀ e ∈ whole f act T s₀ E, ∑ i ∈ Jᶜ, φ e i ^ 2 ≤ τ) :
    let N : ℝ := E * T
    let Γ := J.card * Real.log (1 + N * L / (J.card * lam)) + N * (τ / lam)
    let β := √(lam * br + N * ζr ^ 2) + ρ + Λ * √(lam * bs + N * ζs ^ 2)
    let W := byOutcome lam β (ζr + Λ * ζs) Λ φ η f r cap
    ∑ j ∈ Finset.range E, (best f r T (s₀ j) - paid f r (act j) T (s₀ j)) ≤
      (T * H * (Γ / c) + 2 * β * √(N * (Γ * ((Real.exp c - 1) / c)))) + N * (2 * (ζr + Λ * ζs)) + ∑ j ∈ Finset.range E, W.lag f (before f act T s₀ [] j) (act j) T (s₀ j) := by
  intro N Γ β W
  have eN : ((E * T : ℕ) : ℝ) = N := by push_cast; rfl
  have hβ0 : 0 ≤ β := add_nonneg (add_nonneg (Real.sqrt_nonneg _) hρ) (mul_nonneg hΛ (Real.sqrt_nonneg _))
  refine life_few (W := W) hc h rfl hβ0 rfl (add_nonneg hζr (mul_nonneg hΛ hζs)) hr act T s₀ [] E (fun j hj => ?_) hL J hJ h1 h2
  refine outcome_right (n := E * T) h (by rw [eN]) rfl (fun s a => (hr s a).1) hcap hΛ even hθ pay hΘ out hζs ?_ (quiet j hj)
  rw [before_eq, List.append_nil, whole_length]; exact Nat.mul_le_mul_right T hj.le

end Memory

/-! ### How likely it is that the noise stays quiet -/

section Noise
open MeasureTheory Bamdp.LifeList
variable {S A E k Ω : Type*} [Fintype k] [DecidableEq k] {mΩ : MeasurableSpace Ω} {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ} {lam v : ℝ} {φ : E → k → ℝ}

/-- The record of the first `t` acts of a life `e`. -/
def taped (e : ℕ → E) : ℕ → List E
  | 0 => []
  | t + 1 => e t :: taped e t

lemma taped_length (e : ℕ → E) : ∀ t, (taped e t).length = t
  | 0 => rfl
  | t + 1 => by rw [taped, List.length_cons, taped_length e t]

/-- Records before trips are such records, of one life. -/
lemma on_tape (f : S → A → S) (act : ℕ → ℕ → S → A) (T : ℕ) (s₀ : ℕ → S) [Fintype A] [Nonempty A] : ∃ e : ℕ → S × A, ∀ j, before f act T s₀ [] j = taped e (j * T) := by
  set l := fun j => lived f (act j) T (s₀ j) with hl
  have ll : ∀ j, (l j).length = T := fun j => lived_length _ _ _
  refine ⟨fun t => ((l (t / T))[t % T]?).getD (s₀ 0, Classical.arbitrary A), fun j => ?_⟩
  set e : ℕ → S × A := fun t => ((l (t / T))[t % T]?).getD (s₀ 0, Classical.arbitrary A) with he
  induction j with
  | zero => rw [zero_mul]; rfl
  | succ j ih =>
    have h1 : ∀ i ≤ T, taped e (j * T + i) = ((l j).take i).reverse ++ before f act T s₀ [] j := fun i => by
      induction i with
      | zero => intro _; rw [add_zero, ← ih]; rfl
      | succ i ihi =>
        intro hi
        have h2 : (j * T + i) / T = j := by rw [mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hi, add_zero]
        have h3 : (j * T + i) % T = i := by rw [mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
        have h4 : i < (l j).length := by rw [ll]; exact hi
        have h5 : e (j * T + i) = (l j)[i] := by simp only [he, h2, h3, List.getElem?_eq_getElem h4, Option.getD_some]
        rw [← add_assoc, taped, ihi (by omega), h5, List.take_succ_eq_append_getElem h4, List.reverse_append]; rfl
    rw [add_mul, one_mul, h1 T le_rfl, before, List.take_of_length_le (ll j).le]

lemma cov_info (h : 0 < lam) (hv : 0 < v) (e : ℕ → E) : ∀ t, (cov v ((v / lam) • (1 : Matrix k k ℝ)) (fun t => φ (e t)) t)⁻¹ = v⁻¹ • info lam φ (taped e t)
  | 0 => by
    have e1 : info lam φ (taped e 0) = lam • (1 : Matrix k k ℝ) := by simp [info, taped]
    rw [e1, cov, smul_smul]
    refine inv_eq_right_inv ?_
    rw [smul_mul_smul_comm, Matrix.one_mul, show v / lam * (v⁻¹ * lam) = 1 by field_simp, one_smul]
  | t + 1 => by
    have hP : ((v / lam) • (1 : Matrix k k ℝ)).PosDef := PosDef.one.smul (div_pos hv h)
    rw [cov, Belief.stepP_inv hv (cov_pos hv hP t), cov_info h hv e t, taped, info, smul_add]

lemma center_told (h : 0 < lam) (hv : 0 < v) (e : ℕ → E) (η : ℕ → ℝ) : ∀ t, info lam φ (taped e t) *ᵥ center v ((v / lam) • (1 : Matrix k k ℝ)) 0 (fun t => φ (e t)) η t = told φ η 0 (taped e t)
  | 0 => by rw [center, mulVec_zero]; rfl
  | t + 1 => by
    have hP : ((v / lam) • (1 : Matrix k k ℝ)).PosDef := PosDef.one.smul (div_pos hv h)
    have hC := cov_pos (φ := fun t => φ (e t)) hv hP t
    have ih := center_told h hv e η t
    set P := cov v ((v / lam) • (1 : Matrix k k ℝ)) (fun t => φ (e t)) t
    set C := center v ((v / lam) • (1 : Matrix k k ℝ)) 0 (fun t => φ (e t)) η t
    set x := φ (e t)
    have hs := Belief.spread_pos (φ := x) hv hC
    have h1 : info lam φ (taped e t) = v • P⁻¹ := by rw [cov_info h hv e t, smul_smul, mul_inv_cancel₀ hv.ne', one_smul]
    have h2 : info lam φ (taped e t) *ᵥ Belief.gain v P x = (v * (Belief.spread v P x)⁻¹) • x := by
      rw [Belief.gain, h1, smul_mulVec, mulVec_smul, mulVec_mulVec, nonsing_inv_mul _ hC.det_pos.ne'.isUnit, one_mulVec, smul_smul]
    have h3 : x ⬝ᵥ Belief.gain v P x = 1 - v * (Belief.spread v P x)⁻¹ := by
      rw [Belief.gain, dotProduct_smul, smul_eq_mul]
      have : x ⬝ᵥ P *ᵥ x = Belief.spread v P x - v := by unfold Belief.spread; ring
      rw [this]; field_simp
    have h4 : info lam φ (taped e (t + 1)) = info lam φ (taped e t) + vecMulVec x x := rfl
    rw [center, h4, add_mulVec, mulVec_add, ih, mulVec_smul, h2, vecMulVec_mulVec, dotProduct_add, dotProduct_smul, h3, taped, told, taped_length, Pi.zero_apply, zero_add]
    ext i
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op]
    ring

/-- **The noise stays quiet.** Noise in shown pay with mean 0 given the past, no wilder than normal noise of size `v`; acts may be chosen by all that was shown before. With chance `1 - δ`, at all times up to `n` at once, the noise is read as at most `ρ` widths, if `ρ² ≥ v (Γ + 2 log (1 / δ))` and `Γ` bounds what the record gains. No hope is in it, so it serves for every hope. -/
theorem quiet [Nonempty k] {e : Ω → ℕ → E} {η : Ω → ℕ → ℝ} {δ ρ Γ : ℝ} (h : 0 < lam) (hv : 0 < v) (hδ : 0 < δ) (n : ℕ) (me : ∀ t, Measurable[ℱ t] fun ω => φ (e ω t)) (mη : ∀ t, Measurable[ℱ (t + 1)] fun ω => η ω t)
    (tame : ∀ t < n, Tame Pr (ℱ t) v (fun _ => 0) fun ω => η ω t) (hρ0 : 0 ≤ ρ) (hρ : v * (Γ + 2 * Real.log (1 / δ)) ≤ ρ ^ 2) (hΓ : ∀ ω, ∀ t ≤ n, gain lam φ [] (taped (e ω) t) ≤ Γ) :
    Pr {ω | ∃ t ≤ n, ¬ Quiet lam ρ φ (η ω) (taped (e ω) t)} ≤ ENNReal.ofReal δ := by
  have hP : ((v / lam) • (1 : Matrix k k ℝ)).PosDef := PosDef.one.smul (div_pos hv h)
  refine le_trans (measure_mono ?_) (sure_tame (S0 := 0) (θ := 0) (φ := fun ω t => φ (e ω t)) (y := η) me mη hv hP hδ n fun t ht => by simpa using tame t ht)
  rintro ω ⟨t, ht, hno⟩
  refine ⟨t, ht, not_lt.1 fun hlt => hno fun x => ?_⟩
  have hC := cov_pos (φ := fun t => φ (e ω t)) hv hP t
  have hi := cov_info (φ := φ) h hv (e ω) t
  have hc := center_told (φ := φ) h hv (e ω) (η ω) t
  have hI := info_pos (φ := φ) h (taped (e ω) t)
  set P := cov v ((v / lam) • (1 : Matrix k k ℝ)) (fun t => φ (e ω t)) t
  set C := center v ((v / lam) • (1 : Matrix k k ℝ)) 0 (fun t => φ (e ω t)) (η ω) t
  set X := info lam φ (taped (e ω) t)
  have e1 : reads lam φ (η ω) 0 (taped (e ω) t) x = x ⬝ᵥ C := by
    rw [reads, ← hc, mulVec_mulVec, nonsing_inv_mul _ hI.det_pos.ne'.isUnit, one_mulVec]
  have e2 : (x ⬝ᵥ C) ^ 2 ≤ width lam φ (taped (e ω) t) x * (C ⬝ᵥ X *ᵥ C) := by
    have := Gaussian.form_sq_le hI.inv x (X *ᵥ C)
    rwa [mulVec_mulVec, nonsing_inv_mul _ hI.det_pos.ne'.isUnit, one_mulVec, dotProduct_comm (X *ᵥ C) C] at this
  have e3 : C ⬝ᵥ X *ᵥ C = v * Belief.energy P C 0 := by
    rw [Belief.energy, hi, zero_sub, mulVec_neg, neg_dotProduct, dotProduct_neg, neg_neg, smul_mulVec, dotProduct_smul, smul_eq_mul, mul_inv_cancel_left₀ hv.ne']
  have e4 : Real.log ((v / lam) • (1 : Matrix k k ℝ)).det - Real.log P.det = gain lam φ [] (taped (e ω) t) := by
    have g := gain_det (φ := φ) h (taped (e ω) t)
    have g0 := cov_info (φ := φ) h hv (e ω) 0
    have d : ∀ (M I : Matrix k k ℝ), M⁻¹ = v⁻¹ • I → I.PosDef → Real.log M.det = Fintype.card k * Real.log v - Real.log I.det := fun M I hM hI => by
      have := congrArg det hM
      rw [det_nonsing_inv, Ring.inverse_eq_inv', det_smul] at this
      have h5 : Real.log M.det = - Real.log (M.det)⁻¹ := by rw [Real.log_inv, neg_neg]
      rw [h5, this, Real.log_mul (by positivity) hI.det_pos.ne', Real.log_pow, Real.log_inv]; ring
    have g1 := d _ _ g0 (info_pos h _)
    change Real.log ((v / lam) • (1 : Matrix k k ℝ)).det = _ at g1
    rw [d P X hi hI, g1]
    have : info lam φ (taped (e ω) 0) = info lam φ ([] : List E) := rfl
    rw [this]; linarith
  have e5 : Belief.energy ((v / lam) • (1 : Matrix k k ℝ)) (0 : k → ℝ) 0 = 0 := by simp [Belief.energy]
  rw [e5, e4, zero_add] at hlt
  have e6 : C ⬝ᵥ X *ᵥ C ≤ ρ ^ 2 := by
    rw [e3]; exact (mul_le_mul_of_nonneg_left (hlt.le.trans (add_le_add_left (hΓ ω t ht) _)) hv.le).trans hρ
  rw [e1, mul_comm, ← Real.sqrt_sq hρ0, ← Real.sqrt_mul (width_nonneg h _ x)]
  exact Real.abs_le_sqrt (e2.trans (mul_le_mul_of_nonneg_left e6 (width_nonneg h _ x)))

end Noise
end Reading
end Bamdp

#print axioms Bamdp.Reading.width_step
#print axioms Bamdp.Reading.widths
#print axioms Bamdp.Reading.gain_few
#print axioms Bamdp.Reading.trip
#print axioms Bamdp.Reading.all_lag
#print axioms Bamdp.Reading.stays
#print axioms Bamdp.Reading.split
#print axioms Bamdp.Reading.no_lag
#print axioms Bamdp.Reading.life
#print axioms Bamdp.Reading.life_few
#print axioms Bamdp.Reading.read
#print axioms Bamdp.Reading.read_out
#print axioms Bamdp.Reading.worth_right
#print axioms Bamdp.Reading.outcome_right
#print axioms Bamdp.Reading.even_of_damped
#print axioms Bamdp.Reading.one_life
#print axioms Bamdp.Reading.on_tape
#print axioms Bamdp.Reading.quiet
