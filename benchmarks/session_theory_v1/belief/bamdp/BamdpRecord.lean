import BamdpMoments

/-!
# One learner for all worlds

"There is a learner that loses little" says nothing if it may be chosen after the world. Here the rule comes first, and two worlds that showed it the same get the same acts. These are the versions with that order of three earlier statements, with the same bounds.

* `one_life_fair` for `BamdpLoops.one_life_plain`. There the learner had to be best by the plainest claims, which use the world only at recorded acts, so only the choice among equally good acts was open to foreknowledge.
* `worth_fair`, `outcome_fair` for `BamdpReading.no_lag`, one for each way of reading. Both read only what was shown, noise and all (`worth_same`, `outcome_same`). `no_lag_fair` is the general form.
* `moments_fair` for `BamdpMoments.moments`, where no learner was claimed to exist. The rule is a map from what was shown and the latent at hand to a conduct. `runs`: every rule has a life in every world.
* `once_each_fair`: the rule of `BamdpMoments.once_each` uses only what its own tries showed.

What it does not say.
* The learner is given what bounds the class: `H` and `reach`; the features, `β`, `ζ`, `cap`; for `moments_fair` also `ρ` and `E`.
* `moments_fair` holds for a way of moments `s` that is given; as the bound holds for each, it holds for the one the life takes.
* `Same` compares pay with its noise, and next states without any.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace Record
open Loops hiding told
open Reading

/-- An act of the largest value. -/
lemma largest {A : Type*} [Fintype A] [Nonempty A] (v : A → ℝ) : ∃ a, Finset.univ.sup' Finset.univ_nonempty v = v a := by
  obtain ⟨a, -, ha⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty (α := A)) v
  exact ⟨a, ha⟩

/-! ### `BamdpLoops.one_life_plain` -/

section Plain
variable {S A : Type*} [Fintype A] [Nonempty A] [MetricSpace (S × A)] {H : ℝ}

/-- The worlds the learner holds possible beforehand: pay between 0 and `H`, next state in `reach`. -/
structure May (H : ℝ) (reach : S → A → Finset S) (f : S → A → S) (r : S → A → ℝ) : Prop where
  pay : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H
  mem : ∀ s a, f s a ∈ reach s a

lemma hope_congr {f f' : S → A → S} {r r' : S → A → ℝ} (c : Claim f r H) (c' : Claim f' r' H) (hp : c.p = c'.p) (hd : c.dest = c'.dest) : ∀ n, hope c n = hope c' n
  | 0 => rfl
  | n + 1 => by
    funext s
    rw [hope, hope]
    refine Finset.sup'_congr _ rfl fun a _ => ?_
    rw [hp, hope_congr c c' hp hd n]
    congr 1
    exact Finset.sup'_congr _ (by rw [hd]) fun _ _ => rfl

lemma by_congr {f f' : S → A → S} {r r' : S → A → ℝ} (c : Claim f r H) (c' : Claim f' r' H) (hp : c.p = c'.p) (hd : c.dest = c'.dest) (n : ℕ) (s : S) (a : A) : by_ c n s a = by_ c' n s a := by
  rw [by_, by_, hp, hope_congr c c' hp hd n]
  congr 1
  exact Finset.sup'_congr _ (by rw [hd]) fun _ _ => rfl

open Classical in
/-- **`one_life_plain` for one learner that doesn't know the world.** `H` and `reach` are given. The learner is one rule for all worlds they allow; in two worlds where the recorded acts did the same it does the same. In each world, from any record and any state, it loses at most `(2 D + 1) H (M + 1) + m₀ H`, `M` the number of acts promising by the first record. -/
theorem one_life_fair (H : ℝ) (reach : S → A → Finset S) : ∃ pick : (S → A → S) → (S → A → ℝ) → Finset (S × A) → ℕ → S → A,
    (∀ f f' r r' K, May H reach f r → May H reach f' r' → (∀ e ∈ K, f e.1 e.2 = f' e.1 e.2 ∧ r e.1 e.2 = r' e.1 e.2) → pick f r K = pick f' r' K) ∧
      ∀ f r (w : May H reach f r) (D : ℕ), Back f D → ∀ (m₀ N : ℕ) (K : Finset (S × A)) (s : S) (P : Finset (S × A)), Promising (plain (fun s a => (w.pay s a).2) reach w.mem K) m₀ N ⊆ ↑P →
        best f r N s - got f r 0 (pick f r) N K s ≤ (2 * D + 1) * H * (P.card + 1) + m₀ * H := by
  choose sel hsel using largest (A := A)
  refine ⟨fun f r K n s => if w : May H reach f r then sel fun a => by_ (plain (fun s a => (w.pay s a).2) reach w.mem K) n s a else Classical.arbitrary A, fun f f' r r' K w w' hK => ?_, fun f r w D hD m₀ N K s P hP => ?_⟩
  · funext n s
    beta_reduce
    rw [dite_eq_left w, dite_eq_left w']
    congr 1; funext a
    refine by_congr _ _ ?_ ?_ n s a
    · funext s a; by_cases h : (s, a) ∈ K
      · simp [plain, h, (hK _ h).2]
      · simp [plain, h]
    · funext s a; by_cases h : (s, a) ∈ K
      · simp [plain, h, (hK _ h).1]
      · simp [plain, h]
  · set c := plain (fun s a => (w.pay s a).2) reach w.mem with hc
    have e1 : (fun K n s => if w : May H reach f r then sel fun a => by_ (plain (fun s a => (w.pay s a).2) reach w.mem K) n s a else Classical.arbitrary A) = fun (K : Finset (S × A)) n s => sel fun a => by_ (c K) n s a := by
      funext K n s; rw [dite_eq_left w]
    change best f r N s - got f r 0 (fun K n s => if w : May H reach f r then sel fun a => by_ (plain (fun s a => (w.pay s a).2) reach w.mem K) n s a else Classical.arbitrary A) N K s ≤ _
    rw [e1]
    have := one_life (c := c) (pick := fun K n s => sel fun a => by_ (c K) n s a) (ε := 0) (δ := 0) le_rfl w.pay hD (fun K n s => hsel fun a => by_ (c K) n s a) (fun K K' hK s a => ?_) (fun K n s a hk => ?_) le_rfl m₀ N P.card K s fun F hF _ => Finset.card_le_card fun e he => by exact_mod_cast hP (hF he)
    · simpa using this
    · by_cases h2 : (s, a) ∈ K
      · simp [c, plain, h2, hK h2]
      · by_cases h3 : (s, a) ∈ K'
        · simp [c, plain, h2, h3, (w.pay s a).2, w.mem s a]
        · simp [c, plain, h2, h3]
    · obtain ⟨j, hj, hd⟩ := hk
      have h2 : (s, a) ∈ K := by rwa [← dist_le_zero.1 hd]
      simp [by_, c, plain, h2]
end Plain

/-! ### `BamdpReading.no_lag` -/

section Lag
variable {S A k : Type*} [Fintype A] [Nonempty A] [Fintype k] [DecidableEq k] {lam β ζ Λ : ℝ}

/-- Two worlds, each with its noise, showed the same at the acts of the record. -/
def Same (f f' : S → A → S) (r r' : S → A → ℝ) (η η' : ℕ → ℝ) : List (S × A) → Prop
  | [] => True
  | e :: K => (f e.1 e.2 = f' e.1 e.2 ∧ r e.1 e.2 + η K.length = r' e.1 e.2 + η' K.length) ∧ Same f f' r r' η η' K

/-- The learner that reads worth hopes by what it was shown. -/
lemma worth_same {φ : S × A → k → ℝ} {cap : ℕ → S → A → ℝ} {f f' : S → A → S} {r r' : S → A → ℝ} {η η' : ℕ → ℝ} {K : List (S × A)} (h : Same f f' r r' η η' K) (V : S → ℝ) :
    (byWorth lam β ζ φ η f r cap).rd K V = (byWorth lam β ζ φ η' f' r' cap).rd K V := by
  have : ∀ K : List (S × A), Same f f' r r' η η' K → told φ η (fun e => r e.1 e.2 + V (f e.1 e.2)) K = told φ η' (fun e => r' e.1 e.2 + V (f' e.1 e.2)) K := fun K => by
    induction K with
    | nil => exact fun _ => rfl
    | cons e K ih =>
      rintro ⟨⟨h1, h2⟩, h3⟩
      rw [told, told, ih h3, h1, add_right_comm, h2, add_right_comm]
  funext s a
  change _ ⬝ᵥ _ *ᵥ _ = _ ⬝ᵥ _ *ᵥ _
  rw [this K h]

/-- So does the one that reads outcomes. -/
lemma outcome_same {ι : Type*} [Fintype ι] {φ : EuclideanSpace ℝ ι × A → k → ℝ} {cap : ℕ → EuclideanSpace ℝ ι → A → ℝ} {f f' : EuclideanSpace ℝ ι → A → EuclideanSpace ℝ ι} {r r' : EuclideanSpace ℝ ι → A → ℝ} {η η' : ℕ → ℝ} {K : List (EuclideanSpace ℝ ι × A)} (h : Same f f' r r' η η' K) (V : EuclideanSpace ℝ ι → ℝ) :
    (byOutcome lam β ζ Λ φ η f r cap).rd K V = (byOutcome lam β ζ Λ φ η' f' r' cap).rd K V := by
  have h1 : ∀ K : List (EuclideanSpace ℝ ι × A), Same f f' r r' η η' K → told φ η (fun e => r e.1 e.2) K = told φ η' (fun e => r' e.1 e.2) K := fun K => by
    induction K with
    | nil => exact fun _ => rfl
    | cons e K ih => rintro ⟨⟨_, h2⟩, h3⟩; rw [told, told, ih h3, h2]
  have h2 : ∀ (i : ι) (K : List (EuclideanSpace ℝ ι × A)), Same f f' r r' η η' K → told φ 0 (fun e => f e.1 e.2 i) K = told φ 0 (fun e => f' e.1 e.2 i) K := fun i K => by
    induction K with
    | nil => exact fun _ => rfl
    | cons e K ih => rintro ⟨⟨h2, _⟩, h3⟩; rw [told, told, ih h3, h2]
  funext s a
  simp only [byOutcome, reads]
  rw [h1 K h]
  simp only [h2 _ K h]

/-- A life by a rule: during trip `j` it acts by the record it had before the trip. -/
def byRule (f : S → A → S) (pick : List (S × A) → ℕ → S → A) (T : ℕ) (s₀ : ℕ → S) (K : List (S × A)) (j : ℕ) : ℕ → S → A :=
  pick (Nat.rec K (fun j R => (lived f (pick R) T (s₀ j)).reverse ++ R) j)

lemma byRule_eq (f : S → A → S) (pick : List (S × A) → ℕ → S → A) (T : ℕ) (s₀ : ℕ → S) (K : List (S × A)) (j : ℕ) : byRule f pick T s₀ K j = pick (before f (byRule f pick T s₀ K) T s₀ K j) := by
  have : ∀ j, before f (byRule f pick T s₀ K) T s₀ K j = Nat.rec K (fun j R => (lived f (pick R) T (s₀ j)).reverse ++ R) j := fun j => by
    induction j with
    | zero => rfl
    | succ j ih => rw [before, ih]; rfl
  rw [this]; rfl

/-- **`no_lag` for one learner that doesn't know the world.** Let a way of hoping be given for each world (and noise) `w`, alike but for how it reads, and let it read by what was shown only (`worth_same`, `outcome_same`). Then there is one rule that does the same wherever it was shown the same, and has no lag in any world. -/
theorem no_lag_fair {Ω : Type*} (W : Ω → Way S A k) (f : Ω → S → A → S) (saw : Ω → Ω → List (S × A) → Prop)
    (one : ∀ w w', (W w).lam = (W w').lam ∧ (W w).φ = (W w').φ ∧ (W w).β = (W w').β ∧ (W w).ζ = (W w').ζ ∧ (W w).cap = (W w').cap ∧ (W w).trim = (W w').trim) (read : ∀ w w' K, saw w w' K → (W w).rd K = (W w').rd K) :
    ∃ pick : Ω → List (S × A) → ℕ → S → A, (∀ w w' K, saw w w' K → pick w K = pick w' K) ∧
      ∀ w T s₀ K j, let act := byRule (f w) (pick w) T s₀ K; act j = pick w (before (f w) act T s₀ K j) ∧ (W w).lag (f w) (before (f w) act T s₀ K j) (act j) T (s₀ j) = 0 := by
  choose sel hsel using largest (A := A)
  have hq : ∀ w w' K, saw w w' K → ∀ n V, (W w).q K n V = (W w').q K n V := fun w w' K h n V => by
    obtain ⟨h1, h2, h3, h4, h5, _⟩ := one w w'
    funext s a; rw [Way.q, Way.q, read w w' K h, h1, h2, h3, h4, h5]
  have hh : ∀ w w' K, saw w w' K → ∀ n, (W w).hope K n = (W w').hope K n := fun w w' K h n => by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [Way.hope, Way.hope, ih, (one w w').2.2.2.2.2]
      congr 1; funext s; rw [Way.top, Way.top, hq w w' K h]
  refine ⟨fun w K n s => sel ((W w).q K n ((W w).hope K n) s), fun w w' K h => ?_, fun w T s₀ K j => ?_⟩
  · funext n s; beta_reduce; rw [hh w w' K h, hq w w' K h]
  · refine ⟨byRule_eq _ _ _ _ _ _, ?_⟩
    rw [byRule_eq]
    generalize before (f w) _ T s₀ K j = R
    have : ∀ n s, (W w).lag (f w) R (fun n s => sel ((W w).q R n ((W w).hope R n) s)) n s = 0 := fun n => by
      induction n with
      | zero => exact fun _ => rfl
      | succ n ih => exact fun s => by rw [Way.lag, ih, add_zero, sub_eq_zero]; exact hsel _
    exact this T (s₀ j)

/-- For the learner that reads worth: a world is what acts do and pay, and its noise. -/
theorem worth_fair (lam β ζ : ℝ) (φ : S × A → k → ℝ) (cap : ℕ → S → A → ℝ) :
    let W := fun w : (S → A → S) × (S → A → ℝ) × (ℕ → ℝ) => byWorth lam β ζ φ w.2.2 w.1 w.2.1 cap
    ∃ pick : (S → A → S) × (S → A → ℝ) × (ℕ → ℝ) → List (S × A) → ℕ → S → A, (∀ w w' K, Same w.1 w'.1 w.2.1 w'.2.1 w.2.2 w'.2.2 K → pick w K = pick w' K) ∧
      ∀ w T s₀ K j, let act := byRule w.1 (pick w) T s₀ K; act j = pick w (before w.1 act T s₀ K j) ∧ (W w).lag w.1 (before w.1 act T s₀ K j) (act j) T (s₀ j) = 0 :=
  no_lag_fair (fun w : (S → A → S) × (S → A → ℝ) × (ℕ → ℝ) => byWorth lam β ζ φ w.2.2 w.1 w.2.1 cap) (fun w => w.1) (fun w w' => Same w.1 w'.1 w.2.1 w'.2.1 w.2.2 w'.2.2) (fun _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩) fun _ _ _ h => funext fun V => worth_same h V

/-- And for the one that reads outcomes. -/
theorem outcome_fair {ι : Type*} [Fintype ι] (lam β ζ Λ : ℝ) (φ : EuclideanSpace ℝ ι × A → k → ℝ) (cap : ℕ → EuclideanSpace ℝ ι → A → ℝ) :
    let X := EuclideanSpace ℝ ι
    let W := fun w : (X → A → X) × (X → A → ℝ) × (ℕ → ℝ) => byOutcome lam β ζ Λ φ w.2.2 w.1 w.2.1 cap
    ∃ pick : (X → A → X) × (X → A → ℝ) × (ℕ → ℝ) → List (X × A) → ℕ → X → A, (∀ w w' K, Same w.1 w'.1 w.2.1 w'.2.1 w.2.2 w'.2.2 K → pick w K = pick w' K) ∧
      ∀ w T s₀ K j, let act := byRule w.1 (pick w) T s₀ K; act j = pick w (before w.1 act T s₀ K j) ∧ (W w).lag w.1 (before w.1 act T s₀ K j) (act j) T (s₀ j) = 0 :=
  no_lag_fair (fun w : (EuclideanSpace ℝ ι → A → EuclideanSpace ℝ ι) × (EuclideanSpace ℝ ι → A → ℝ) × (ℕ → ℝ) => byOutcome lam β ζ Λ φ w.2.2 w.1 w.2.1 cap) (fun w => w.1) (fun w w' => Same w.1 w'.1 w.2.1 w'.2.1 w.2.2 w'.2.2) (fun _ _ => ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩) fun _ _ _ h => funext fun V => outcome_same h V

end Lag

/-! ### `BamdpMoments.moments` -/

section Moments
open Moments Trips
variable {M C k : Type*} [Fintype C] [Nonempty C] [Fintype k] [DecidableEq k] {lam ρ : ℝ} {φ : M × C → k → ℝ}

/-- What was shown: each moment and conduct with the pay that was shown for it, noise and all. -/
def shown {E : Type*} (y : E → ℝ) (η : ℕ → ℝ) : List E → List (E × ℝ)
  | [] => []
  | e :: K => (e, y e + η K.length) :: shown y η K

lemma shown_fst {E : Type*} (y : E → ℝ) (η : ℕ → ℝ) : ∀ K, (shown y η K).map Prod.fst = K
  | [] => rfl
  | e :: K => by rw [shown, List.map_cons, shown_fst y η K]

lemma shown_told {E : Type*} (φ : E → k → ℝ) (y : E → ℝ) (η : ℕ → ℝ) : ∀ K, ((shown y η K).map fun p => p.2 • φ p.1).sum = told φ η y K
  | [] => rfl
  | e :: K => by rw [shown, List.map_cons, List.sum_cons, shown_told φ y η K]; rfl

/-- **`moments` for one learner that doesn't know the world.** It is a map from what was shown and the latent at hand to a conduct, so it can't see more. It knows the features, `H`, `b`, `ζ`, `ρ`, and `E`. In every world alike in these features, wherever its life leads it (`s`), it loses at most this. -/
theorem moments_fair {H b ζ c L τ : ℝ} (h : 0 < lam) (hc : 0 < c) (hζ : 0 ≤ ζ) (hρ : 0 ≤ ρ) (hL : 0 ≤ L) (E : ℕ) (φ : M × C → k → ℝ) : ∃ pick : List ((M × C) × ℝ) → M → C,
    ∀ (pay : M → C → ℝ) (θ : k → ℝ) (η : ℕ → ℝ) (s : ℕ → M) (x : ℕ → C), let e := fun t => (s t, x t)
      (∀ j, x j = pick (shown (fun e => pay e.1 e.2) η (taped e j)) (s j)) → (∀ m x, 0 ≤ pay m x ∧ pay m x ≤ H) → θ ⬝ᵥ θ ≤ b → (∀ e : M × C, |pay e.1 e.2 - φ e ⬝ᵥ θ| ≤ ζ) → (∀ j < E, Quiet lam ρ φ η (taped e j)) →
      ∀ J : Finset k, J.Nonempty → (∀ j < E, ∑ i ∈ J, φ (e j) i ^ 2 ≤ L) → (∀ j < E, ∑ i ∈ Jᶜ, φ (e j) i ^ 2 ≤ τ) →
      let Γ := J.card * Real.log (1 + E * L / (J.card * lam)) + E * (τ / lam)
      let β := √(lam * b + E * ζ ^ 2) + ρ
      ∑ j ∈ Finset.range E, (Finset.univ.sup' Finset.univ_nonempty (pay (s j)) - pay (s j) (x j)) ≤ H * (Γ / c) + 2 * β * √(E * (Γ * ((Real.exp c - 1) / c))) + E * (2 * ζ) := by
  choose sel hsel using largest (A := C)
  let β := √(lam * b + E * ζ ^ 2) + ρ
  let guess : List ((M × C) × ℝ) → M → C → ℝ := fun R m x => min H (φ (m, x) ⬝ᵥ (info lam φ (R.map Prod.fst))⁻¹ *ᵥ (R.map fun p => p.2 • φ p.1).sum + β * √(width lam φ (R.map Prod.fst) (φ (m, x))) + ζ)
  refine ⟨fun R m => sel (guess R m), ?_⟩
  intro pay θ η s x e hx hr hθ alike quiet J hJ h1 h2
  have main := moments (φ := φ) (η := η) (pay := pay) (θ := θ) h hc hr hθ hζ alike s x E hρ quiet hL J hJ h1 h2
  refine main.trans (le_of_eq ?_)
  rw [Finset.sum_eq_zero, add_zero]
  intro j _
  have e1 : hoped lam β ζ H φ η pay (taped e j) (s j) = guess (shown (fun e => pay e.1 e.2) η (taped e j)) (s j) := by
    funext x; simp only [hoped, guess, reads]; rw [shown_fst, shown_told]
  change Finset.univ.sup' Finset.univ_nonempty (hoped lam β ζ H φ η pay (taped e j) (s j)) - hoped lam β ζ H φ η pay (taped e j) (s j) (x j) = 0
  rw [e1, hsel, sub_eq_zero]; congr 1; exact (hx j).symm

/-- Every rule has such a life, in every world. -/
lemma runs (pick : List ((M × C) × ℝ) → M → C) (y : M × C → ℝ) (η : ℕ → ℝ) (s : ℕ → M) : ∃ x : ℕ → C, ∀ j, x j = pick (shown y η (taped (fun t => (s t, x t)) j)) (s j) := by
  let R : ℕ → List (M × C) := fun j => Nat.rec [] (fun j R => (s j, pick (shown y η R) (s j)) :: R) j
  have hR : ∀ j, taped (fun t => (s t, pick (shown y η (R t)) (s t))) j = R j := fun j => by
    induction j with
    | zero => rfl
    | succ j ih => rw [taped, ih]
  exact ⟨fun j => pick (shown y η (R j)) (s j), fun j => by rw [hR]⟩

/-- `once_each` sees only what trying showed. At a moment of a new kind it tries; at any other it had tried that kind when it was new. So `never_tried` speaks of it too. -/
theorem once_each_fair {K : Type*} [DecidableEq K] (k : ℕ → K) : let x : ℕ → (K → Bool) → Bool := fun j b => if k j ∈ (Finset.range j).image k then b (k j) else true
    ∀ j b b', (∀ i < j, x i b = true → b (k i) = b' (k i)) → x j b = x j b' := by
  intro x j b b' h
  by_cases hj : k j ∈ (Finset.range j).image k
  · have ex : ∃ i, i < j ∧ k i = k j := by obtain ⟨i, hi, e⟩ := Finset.mem_image.1 hj; exact ⟨i, Finset.mem_range.1 hi, e⟩
    obtain ⟨h1, h2⟩ := Nat.find_spec ex
    have new : k (Nat.find ex) ∉ (Finset.range (Nat.find ex)).image k := fun hm => by
      obtain ⟨i, hi, e⟩ := Finset.mem_image.1 hm
      have hi := Finset.mem_range.1 hi
      exact Nat.find_min ex hi ⟨hi.trans h1, e.trans h2⟩
    have h3 := h _ h1 (by simp only [x]; rw [ite_eq_right new])
    simp only [x]; rw [ite_eq_left hj, ite_eq_left hj, ← h2, h3]
  · simp only [x]; rw [ite_eq_right hj, ite_eq_right hj]
end Moments
end Record
end Bamdp

#print axioms Bamdp.Record.one_life_fair
#print axioms Bamdp.Record.worth_same
#print axioms Bamdp.Record.outcome_same
#print axioms Bamdp.Record.byRule_eq
#print axioms Bamdp.Record.no_lag_fair
#print axioms Bamdp.Record.worth_fair
#print axioms Bamdp.Record.outcome_fair
#print axioms Bamdp.Record.moments_fair
#print axioms Bamdp.Record.runs
#print axioms Bamdp.Record.once_each_fair
