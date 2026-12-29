import HeldRate

/-!
# How one approximate closing relation affects later values

Use N = n+1 short values, indexed by Fin (n+1), with coordinates counted
from zero. The relation predicting V (N+1) from those N values has one
fixed residual. Its influence at a later length is a single signed linear
functional. Taking absolute values only after combining all its occurrences
keeps the cancellation due to using the same residual at every length.

This concerns a held rule. A short error guarantee on observed places
can be used only on the support actually covered by that guarantee.
-/

open Finset

namespace AllLengths.Approx
noncomputable section

variable {n : ℕ} {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- Column operator with columns V₁ through V_{n+1}. -/
def read (P : E →ₗ[ℝ] E) (r : E) : (Fin (n+1) → ℝ) →ₗ[ℝ] E :=
  ∑ i : Fin (n+1), (LinearMap.proj i).smulRight (V P r (i.val+1))

lemma read_apply (P : E →ₗ[ℝ] E) (r : E) (a : Fin (n+1) → ℝ) :
    read P r a = ∑ i, a i • V P r (i.val+1) := by
  simp [read, LinearMap.sum_apply]

def unit (i : Fin (n+1)) : Fin (n+1) → ℝ := Pi.single i 1

lemma read_unit (P : E →ₗ[ℝ] E) (r : E) (i : Fin (n+1)) :
    read P r (unit i) = V P r (i.val+1) := by
  rw [read_apply, sum_eq_single i]
  · simp [unit]
  · intro j _ h
    simp [unit, h]
  · simp

variable (P : E →ₗ[ℝ] E) (r : E) (c : Fin (n+1) → ℝ)

/-- The vector c is supplied. Its residual need not be small. -/
def residual := V P r (n+2) - read P r c

def advance (i : Fin (n+1)) : Fin (n+1) → ℝ :=
  if h : i.val + 1 < n+1 then unit ⟨i.val+1,h⟩ else c

/-- Propagate the coefficients using the one supplied relation. -/
def coeff : ℕ → (Fin (n+1) → ℝ)
  | 0 => 0
  | h+1 => unit 0 + ∑ i, (coeff h i) • (advance c i - unit 0)

lemma column (i : Fin (n+1)) :
    P (V P r (i.val+1)) =
      read P r (advance c i - unit 0) +
        if i = Fin.last n then residual P r c else 0 := by
  rw [step, map_sub, read_unit]
  by_cases he : i = Fin.last n
  · subst i
    simp [advance, residual]
  · have hl : i.val+1 < n+1 := by
      have hn : i.val ≠ n := fun h => he (Fin.ext h)
      omega
    rw [ite_eq_right he, advance, dite_eq_left hl, read_unit, add_zero]
    rfl

lemma propagate (a : Fin (n+1) → ℝ) :
    P (read P r a) =
      read P r (∑ i, a i • (advance c i - unit 0)) + a (Fin.last n) • residual P r c := by
  rw [read_apply, map_sum, map_sum]
  simp only [map_smul, column P r c, smul_add, sum_add_distrib, smul_ite, smul_zero,
    sum_ite_eq', mem_univ, ↓reduceIte]

/-- Approximation error is forced only by the coefficient on the last column. -/
lemma step_error (h : ℕ) :
    V P r (h+1) - read P r (coeff c (h+1)) =
      P (V P r h - read P r (coeff c h)) +
        coeff c h (Fin.last n) • residual P r c := by
  have ha : read P r (unit (0 : Fin (n+1))) = r := by
    rw [read_unit]; simp [V]
  rw [V, coeff, map_add, ha, map_sub, propagate]
  abel

/-- Unroll the one-step error. -/
theorem value_error (h : ℕ) :
    V P r h - read P r (coeff c h) =
      ∑ t ∈ range h, coeff c t (Fin.last n) •
        ((P ^ (h-1-t)) (residual P r c)) := by
  induction h with
  | zero => simp [V, coeff]
  | succ h ih =>
    rw [step_error, ih, map_sum, sum_range_succ]
    congr 1
    · refine sum_congr rfl fun t ht => ?_
      have ht' := mem_range.mp ht
      have he : h+1-1-t = h-1-t+1 := by omega
      rw [he, pow_succ', map_smul]
      rfl
    · simp

/-- Signed comparison of all occurrences of the same error. -/
def transport (l : E →ₗ[ℝ] ℝ) (h : ℕ) : E →ₗ[ℝ] ℝ :=
  ∑ t ∈ range h, coeff c t (Fin.last n) • (l.comp (P ^ (h-1-t)))

/-- One exact identity, before taking any absolute values. -/
theorem contrast_eq (l : E →ₗ[ℝ] ℝ) (h : ℕ) :
    l (V P r h) =
      (∑ i, coeff c h i * l (V P r (i.val+1))) +
        transport P c l h (residual P r c) := by
  have he := congrArg l (value_error P r c h)
  rw [map_sub, read_apply, map_sum, map_sum] at he
  rw [add_comm, ← sub_eq_iff_eq_add]
  simpa only [map_smul, transport, LinearMap.sum_apply, LinearMap.smul_apply, smul_eq_mul,
    LinearMap.comp_apply] using he

section Places
variable {X : Type*} [Fintype X] [DecidableEq X]

/-- Absolute mass of a signed reading over a finite place space. -/
def mass (l : (X → ℝ) →ₗ[ℝ] ℝ) := ∑ x, |l (Pi.single x 1)|

/-- The error must be controlled only on the support of this comparison. -/
lemma support_bound (l : (X → ℝ) →ₗ[ℝ] ℝ) (f : X → ℝ) (δ : ℝ)
    (hf : ∀ x, l (Pi.single x 1) ≠ 0 → |f x| ≤ δ) : |l f| ≤ δ * mass l := by
  have hex : l f = ∑ x, f x * l (Pi.single x 1) := by
    have hd : (∑ x, (f x) • (Pi.single x 1 : X → ℝ)) = f := by
      funext i
      rw [Finset.sum_apply, sum_eq_single i]
      · simp
      · intro j _ hj
        simp [Ne.symm hj]
      · simp
    conv => lhs; rw [← hd]
    simp only [map_sum, map_smul, smul_eq_mul]
  rw [hex, mass, mul_sum]
  refine le_trans (abs_sum_le_sum_abs _ _) <| sum_le_sum fun x _ => ?_
  by_cases hx : l (Pi.single x 1) = 0
  · simp [hx]
  · rw [abs_mul]
    exact mul_le_mul_of_nonneg_right (hf x hx) (abs_nonneg _)

variable (T : (X → ℝ) →ₗ[ℝ] (X → ℝ)) (f : X → ℝ) (l : (X → ℝ) →ₗ[ℝ] ℝ)

/-- Matched short claims need only be accurate on the initial comparison.
The closing residual needs its own support condition along the transported
comparison. Accuracy on the initial comparison alone cannot supply it. -/
theorem transfer (h : ℕ) (q : Fin (n+1) → X → ℝ) {δ ε : ℝ}
    (hm : ∀ i, l (q i) = 0)
    (hshort : ∀ (i : Fin (n+1)) x, l (Pi.single x 1) ≠ 0 →
      |V T f (i.val+1) x - q i x| ≤ δ)
    (herr : ∀ x, transport T c l h (Pi.single x 1) ≠ 0 → |residual T f c x| ≤ ε) :
    |l (V T f h)| ≤
      (∑ i, |coeff c h i|) * (δ * mass l) + ε * mass (transport T c l h) := by
  rw [contrast_eq T f c l h, sum_mul]
  refine le_trans (abs_add_le _ _) <| add_le_add ?_ (support_bound _ _ _ herr)
  refine le_trans (abs_sum_le_sum_abs _ _) <| sum_le_sum fun i _ => ?_
  rw [abs_mul]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  have hs := support_bound l (V T f (i.val+1) - q i) δ (hshort i)
  rwa [map_sub, hm i, sub_zero] at hs


lemma transport_le (h : ℕ) :
    mass (transport T c l h) ≤ ∑ t ∈ range h, |coeff c t (Fin.last n)| *
      mass (l.comp (T ^ (h-1-t))) := by
  simp only [mass, transport, LinearMap.sum_apply, LinearMap.smul_apply, smul_eq_mul,
    LinearMap.comp_apply, mul_sum]
  rw [sum_comm (s := range h)]
  refine sum_le_sum fun x _ => ?_
  simpa only [abs_mul] using abs_sum_le_sum_abs (fun t =>
    coeff c t (Fin.last n) * l ((T ^ (h-1-t)) (Pi.single x 1))) (range h)

/-- A uniform sufficient condition. The coefficients are read from c,
while mixing is asked only of the difference of visits in question.
This is not necessary because the two terms of contrast_eq can cancel. -/
theorem stable (h : ℕ) (q : Fin (n+1) → X → ℝ) {δ ε A D : ℝ}
    (hd : 0 ≤ δ) (he : 0 ≤ ε)
    (hm : ∀ i, l (q i) = 0)
    (hshort : ∀ (i : Fin (n+1)) x, l (Pi.single x 1) ≠ 0 →
      |V T f (i.val+1) x - q i x| ≤ δ)
    (herr : ∀ x, transport T c l h (Pi.single x 1) ≠ 0 → |residual T f c x| ≤ ε)
    (hc : ∀ t ≤ h, ∑ i, |coeff c t i| ≤ A)
    (hdif : ∑ t ∈ range h, mass (l.comp (T ^ t)) ≤ D) :
    |l (V T f h)| ≤ A * (δ * mass l) + ε * (A * D) := by
  have ha : 0 ≤ A := le_trans (sum_nonneg fun _ _ => abs_nonneg _) (hc h le_rfl)
  have hn (g : (X → ℝ) →ₗ[ℝ] ℝ) : 0 ≤ mass g := sum_nonneg fun _ _ => abs_nonneg _
  refine le_trans (transfer c T f l h q hm hshort herr) (add_le_add
    (mul_le_mul_of_nonneg_right (hc h le_rfl) (mul_nonneg hd (hn l)))
    (mul_le_mul_of_nonneg_left (le_trans (transport_le c T l h) ?_) he))
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hdif ha)
  rw [← sum_range_reflect (fun t => mass (l.comp (T ^ t))) h, mul_sum]
  refine sum_le_sum fun t ht => mul_le_mul_of_nonneg_right ?_ (hn _)
  exact le_trans (single_le_sum (f := fun i => |coeff c t i|) (fun i _ => abs_nonneg _)
    (mem_univ (Fin.last n))) (hc t (mem_range.mp ht).le)

/-- A finite stochastic transition is power bounded. A positive linear map
preserving constants suffices, including a deterministic transition. -/
lemma powerBounded_of_markov (hp : Monotone T) (hc : ∀ a : ℝ, T (fun _ => a) = fun _ => a) :
    HeldRate.PowerBounded T := by
  intro u g
  let C := ∑ x, |u x|
  have ht : ∀ k : ℕ, ∀ x, |(T ^ k) u x| ≤ C := by
    intro k
    induction k with
    | zero =>
      intro x
      exact single_le_sum (f := fun i => |u i|) (fun i _ => abs_nonneg _) (mem_univ x)
    | succ k ih =>
      have hlo := hp (show (fun _ => -C) ≤ (T ^ k) u from fun x => (abs_le.mp (ih x)).1)
      have hhi := hp (show (T ^ k) u ≤ (fun _ => C) from fun x => (abs_le.mp (ih x)).2)
      rw [hc] at hlo hhi
      intro x
      rw [pow_succ']
      exact abs_le.mpr ⟨hlo x, hhi x⟩
  exact ⟨C * mass g, fun k => support_bound g _ C fun x _ => ht k x⟩

/-- A unique vector of long-run rates controls every comparison. These
rates may differ between recurrent classes. -/
theorem markov_rate (hp : Monotone T) (hc : ∀ a : ℝ, T (fun _ => a) = fun _ => a) :
    ∃ v : X → ℝ, T v = v ∧
      ∀ g : (X → ℝ) →ₗ[ℝ] ℝ, (∃ R : ℝ, ∀ h, |g (V T f h)| ≤ R) ↔ g v = 0 := by
  have hb := powerBounded_of_markov T hp hc
  obtain ⟨v, u, hv, hr⟩ := HeldRate.decompose hb f
  exact ⟨v, hv, HeldRate.bounded_iff hb hv hr⟩

end Places

#print axioms propagate
#print axioms value_error
#print axioms contrast_eq
#print axioms transfer
#print axioms stable
#print axioms markov_rate

end
end AllLengths.Approx
