import BamdpHillTop

/-!
# When looking and using are the same acts

`BamdpShapeConvex` and `BamdpHillTop` keep looking and using apart. A body has one set of joints: each act `q t` earns and shows at once, and what it shows is `q t ⬝ θ` with noise of variance `v`. So acts of use may blur or cancel a departure. How much is still lost?

* `two_sided`: to go off by `w` and then by `-w` from ONE act `h` shows at least as much of `w` as two departures from nought, whatever `h` is. The way the acts of use point drops out.
* `once_known`: so if the first `2 D` acts go off both ways from the old act in each direction, then at every later turn, WHATEVER is done from then on, not knowing costs at most `K / (l + 2 c² / v)`.
* `shared`: with departures of a fit size, the prices of those departures and what not knowing costs over `T` turns come to at most `2 D K / l + √(2 a v D K T)`.

**Reading.** The upper bound has the same order in `D`, `K` and `T` as that of `BamdpHillTop`. Later acts can only add to what is known.

## Limits

* An upper side by a life that is easy to write down; its stages and its size are of the proof and not for an agent. Whether the loss is still one hill when acts are shared is for `BamdpSharedHill`.
* In the first `2 D` turns the act is held about `h`, so what is lost there is by what was known at BIRTH, more than the sum in `shared` counts; the right side covers that too (`at_birth`). The price of any later departure is not counted.
* The departures are of size `T ^ (1/4)`.
* `K` bounds what matters at each turn, whatever was done. By hand: that a turn's loss is the price of the departure and the cost of not knowing, which needs a pay that is quadratic about the best act and a departure even in sign; and that doubt is `S⁻¹` also when later acts hang on what was seen, which holds for a normal prior and normal noise.
* Linear in the hidden, near the old way.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace SameActs
open ShapeConvex HillTop

variable {ι : Type*} [Fintype ι] {D T : ℕ}

/-- **Both ways from one act.** -/
theorem two_sided {d : Type*} [Fintype d] (h w y : d → ℝ) : 2 * (w ⬝ᵥ y) ^ 2 ≤ ((h + w) ⬝ᵥ y) ^ 2 + ((h - w) ⬝ᵥ y) ^ 2 := by
  rw [add_dotProduct, sub_dotProduct]; nlinarith [sq_nonneg (h ⬝ᵥ y)]

/-- What is known at turn `t` after the acts `q`. -/
noncomputable def after (Λ : Matrix (Fin D) (Fin D) ℝ) (v : ℝ) (q : Fin T → Fin D → ℝ) (t : Fin T) : Matrix (Fin D) (Fin D) ℝ := known Λ (fun s => v⁻¹ • vecMulVec (q s) (q s)) t

lemma after_form (Λ : Matrix (Fin D) (Fin D) ℝ) (v : ℝ) (q : Fin T → Fin D → ℝ) (t : Fin T) (y : Fin D → ℝ) :
    y ⬝ᵥ after Λ v q t *ᵥ y = y ⬝ᵥ Λ *ᵥ y + ∑ s with s < t, v⁻¹ * (q s ⬝ᵥ y) ^ 2 := by
  rw [after, known, add_mulVec, dotProduct_add, sum_mulVec, dotProduct_sum]
  congr 1
  refine sum_congr rfl fun s _ => ?_
  rw [smul_mulVec, dotProduct_smul, vecMulVec_mulVec, smul_eq_mul]
  simp [dotProduct_comm y (q s), pow_two]

lemma after_pos {Λ : Matrix (Fin D) (Fin D) ℝ} (hΛ : Λ.PosDef) {v : ℝ} (v0 : 0 < v) (q : Fin T → Fin D → ℝ) (t : Fin T) : (after Λ v q t).PosDef :=
  known_pos hΛ (fun s => by
    have : (vecMulVec (q s) (q s)).PosSemidef := by simpa using posSemidef_vecMulVec_self_star (q s)
    exact this.smul (inv_pos.2 v0).le) t

variable {Λ : Matrix (Fin D) (Fin D) ℝ} (hΛ : Λ.PosDef) {l v : ℝ} (l0 : 0 < l) (v0 : 0 < v) (hl : ∀ y, l * (y ⬝ᵥ y) ≤ y ⬝ᵥ Λ *ᵥ y)
  {x : Fin T → ι → Fin D → ℝ} {K : ℝ} (K0 : 0 < K) (hK : ∀ t, ∑ i, x t i ⬝ᵥ x t i ≤ K) (hT : 2 * D ≤ T)
  {h : Fin D → ℝ} {c : ℝ} {q : Fin T → Fin D → ℝ}
  (up : ∀ i : Fin D, q ⟨2 * i, by omega⟩ = h + c • Pi.single i 1) (down : ∀ i : Fin D, q ⟨2 * i + 1, by omega⟩ = h - c • Pi.single i 1)
include hΛ l0 v0 hl hK up down

/-- **Whatever is done later.** -/
theorem once_known (t : Fin T) (ht : 2 * D ≤ (t : ℕ)) : ∑ i, doubt (after Λ v q t) (x t i) ≤ K / (l + 2 * c ^ 2 / v) := by
  have g0 : 0 < l + 2 * c ^ 2 / v := by positivity
  have high : ∀ y, (l + 2 * c ^ 2 / v) * (y ⬝ᵥ y) ≤ y ⬝ᵥ after Λ v q t *ᵥ y := fun y => by
    rw [after_form]
    let f : Fin D × Bool → Fin T := fun p => ⟨2 * p.1 + if p.2 then 1 else 0, lt_of_lt_of_le (by have := p.1.2; split_ifs <;> omega : _ < 2 * D) hT⟩
    have fi : Function.Injective f := fun ⟨i, a⟩ ⟨j, b⟩ e => by
      have e' : 2 * (i : ℕ) + (if a then 1 else 0) = 2 * (j : ℕ) + if b then 1 else 0 := by simpa [f] using e
      cases a <;> cases b <;> simp at e' ⊢ <;> omega
    have one : ∀ i : Fin D, 2 * c ^ 2 / v * y i ^ 2 ≤ ∑ a : Bool, v⁻¹ * (q (f (i, a)) ⬝ᵥ y) ^ 2 := fun i => by
      have h1 := two_sided h (c • Pi.single i 1) y
      have h2 : (c • Pi.single i (1 : ℝ)) ⬝ᵥ y = c * y i := by simp
      rw [h2] at h1
      have h3 : q (f (i, true)) = h - c • Pi.single i 1 := (congrArg q (Fin.ext rfl)).trans (down i)
      have h4 : q (f (i, false)) = h + c • Pi.single i 1 := (congrArg q (Fin.ext rfl)).trans (up i)
      rw [Fintype.sum_bool, h3, h4, ← mul_add]
      calc _ = v⁻¹ * (2 * (c * y i) ^ 2) := by field_simp
        _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (inv_pos.2 v0).le
    have sub : ∑ i : Fin D, 2 * c ^ 2 / v * y i ^ 2 ≤ ∑ s with s < t, v⁻¹ * (q s ⬝ᵥ y) ^ 2 := by
      calc _ ≤ ∑ i : Fin D, ∑ a : Bool, v⁻¹ * (q (f (i, a)) ⬝ᵥ y) ^ 2 := sum_le_sum fun i _ => one i
        _ = ∑ p : Fin D × Bool, v⁻¹ * (q (f p) ⬝ᵥ y) ^ 2 := (Fintype.sum_prod_type fun p : Fin D × Bool => v⁻¹ * (q (f p) ⬝ᵥ y) ^ 2).symm
        _ = ∑ s ∈ univ.map ⟨f, fi⟩, v⁻¹ * (q s ⬝ᵥ y) ^ 2 := by rw [sum_map]; rfl
        _ ≤ _ := sum_le_sum_of_subset_of_nonneg (fun s hs => by
              obtain ⟨⟨i, a⟩, _, rfl⟩ := mem_map.1 hs
              refine mem_filter.2 ⟨mem_univ _, Fin.lt_def.2 ?_⟩
              have := i.2
              change 2 * (i : ℕ) + (if a then 1 else 0) < t
              split_ifs <;> omega) fun s _ _ => mul_nonneg (inv_pos.2 v0).le (sq_nonneg _)
    have e : ∑ i : Fin D, 2 * c ^ 2 / v * y i ^ 2 = 2 * c ^ 2 / v * (y ⬝ᵥ y) := by simp only [dotProduct, mul_sum, pow_two]
    linarith [hl y]
  refine (sum_le_sum fun i _ => doubt_le (after_pos hΛ v0 q t) g0 high (x t i)).trans ?_
  rw [← sum_div]
  exact div_le_div_of_nonneg_right (hK t) g0.le

omit up down in
/-- Before that, no more than at birth. -/
lemma at_birth (q : Fin T → Fin D → ℝ) (t : Fin T) : ∑ i, doubt (after Λ v q t) (x t i) ≤ K / l := by
  refine (sum_le_sum fun i _ => doubt_le (after_pos hΛ v0 q t) l0 (fun y => ?_) (x t i)).trans ?_
  · rw [after_form]
    have : 0 ≤ ∑ s with s < t, v⁻¹ * (q s ⬝ᵥ y) ^ 2 := sum_nonneg fun s _ => mul_nonneg (inv_pos.2 v0).le (sq_nonneg _)
    linarith [hl y]
  · rw [← sum_div]; exact div_le_div_of_nonneg_right (hK t) l0.le

include K0 in
/-- All that not knowing costs. -/
lemma whole_doubt : ∑ t, ∑ i, doubt (after Λ v q t) (x t i) ≤ 2 * D * (K / l) + T * (K / (l + 2 * c ^ 2 / v)) := by
  have g0 : 0 ≤ K / (l + 2 * c ^ 2 / v) := by positivity
  have each : ∀ t : Fin T, ∑ i, doubt (after Λ v q t) (x t i) ≤ (if (t : ℕ) < 2 * D then K / l else 0) + K / (l + 2 * c ^ 2 / v) := fun t => by
    split_ifs with ht
    · linarith [at_birth hΛ l0 v0 hl hK q t]
    · linarith [once_known hΛ l0 v0 hl hK hT up down t (not_lt.1 ht)]
  refine (sum_le_sum fun t _ => each t).trans (le_of_eq ?_)
  rw [sum_add_distrib, Fin.sum_univ_eq_sum_range (fun t => if t < 2 * D then K / l else 0) T, ← sum_filter]
  have : (range T).filter (· < 2 * D) = range (2 * D) := by ext t; simp; omega
  rw [this]; simp

omit up down in
include K0 hT in
/-- **One body for both.** `c` is how far the `2 D` departures go, each at the price `a c² / 2`; what is done after them is arbitrary, and its price isn't counted. -/
theorem shared (D0 : 0 < D) {a : ℝ} (a0 : 0 < a) : ∃ c : ℝ, 0 < c ∧ ∀ (h : Fin D → ℝ) (q : Fin T → Fin D → ℝ),
    (∀ i : Fin D, q ⟨2 * i, by omega⟩ = h + c • Pi.single i 1) → (∀ i : Fin D, q ⟨2 * i + 1, by omega⟩ = h - c • Pi.single i 1) →
      2 * D * (a * c ^ 2 / 2) + ∑ t, ∑ i, doubt (after Λ v q t) (x t i) ≤ 2 * D * K / l + √(2 * a * v * D * K * T) := by
  have d0 : (0 : ℝ) < D := by exact_mod_cast D0
  have t0 : (0 : ℝ) < T := by exact_mod_cast (show 0 < T by omega)
  set R := √(2 * a * v * D * K * T) with hR
  have R0 : 0 < R := Real.sqrt_pos.2 (by positivity)
  have RR : R * R = 2 * a * v * D * K * T := Real.mul_self_sqrt (by positivity)
  refine ⟨√(R / (2 * a * D)), Real.sqrt_pos.2 (by positivity), fun h q up down => ?_⟩
  have w := whole_doubt hΛ l0 v0 hl K0 hK hT up down
  rw [Real.sq_sqrt (by positivity)] at w ⊢
  have h1 : (T : ℝ) * (K / (l + 2 * (R / (2 * a * D)) / v)) ≤ R / 2 := by
    calc (T : ℝ) * (K / (l + 2 * (R / (2 * a * D)) / v)) ≤ T * (K / (2 * (R / (2 * a * D)) / v)) := by gcongr; linarith
      _ = (2 * a * v * D * K * T) / (2 * R) := by field_simp
      _ = R / 2 := by rw [← RR]; field_simp
  have h2 : 2 * (D : ℝ) * (a * (R / (2 * a * D)) / 2) = R / 2 := by field_simp
  rw [h2, mul_div_assoc]
  linarith

end SameActs
end Bamdp
#print axioms Bamdp.SameActs.two_sided
#print axioms Bamdp.SameActs.once_known
#print axioms Bamdp.SameActs.shared
