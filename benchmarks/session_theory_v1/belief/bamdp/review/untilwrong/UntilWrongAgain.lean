import BamdpMetAgain

/-!
# Reading `BamdpMetAgain`

* `as_at_first`: under the hypotheses of `met_again` a round begun at any record of home, the very first too, holds no more to better than `q τ` times the average act of the life. So the agent has nothing to learn, or `q` pays for it.
* `one_slip`: in `inn` one wrong act in all of the life, and the bound of `inn_again` leaves `2 / 5` an act for every `ε`.
* `by_homes`, `own_homes`, `homes`: the same without that. Only the rounds the OTHER begins are added up, each at its own size; `C` has to hold for the values read at home, and rounds have to be alike only where the value is the same. No `τ`, no `N`, no `w`. Home everywhere it is `covered`, one value at home it is `met_again`.
* `first_times`: `never_back` for any order of values: nobody is wrong less often than `1 - 1 / |A|` times the number of DIFFERENT values met. `one_rule`: that needs answers that don't hang together; every value new, one right act for all, and one act is wrong in all.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace MetAgain
namespace Checks
open Ladder LossyMemory ActByAct UntoldPrior

section First
variable {H A O : Type*} [Fintype O] {home : H → Prop} [DecidablePred home] {L : Life H A O} {α : ℕ → H → A}

/-- **`alike` leaves nothing to learn.** -/
theorem as_at_first {g : ℕ → H → ℝ} (g0 : ∀ n x, 0 ≤ g n x) {T : ℕ → H → ℝ} {τ : ℝ} (hτ : 0 < τ) (B : Back L α home T τ) {c q : ℝ} (c0 : 0 ≤ c) (q0 : 0 < q) {w : ℕ} (hc : ∀ n x, home x → round L α home g n x ≤ c)
    (alike : ∀ n x, w ≤ n → home x → c ≤ q * round L α home g n x) {N : ℕ} (hN : w ≤ N) {x : H} (hx : home x) (n : ℕ) {y : H} (hy : home y) :
    (N - w) * round L α home g n y ≤ q * τ * toll L α g N x := by
  have t := goes_round B hτ g0 (c := c / q) (by positivity) (fun n y hn hy => (div_le_iff₀' q0).2 (alike n y hn hy)) N x
  have z : away L α home g N x = 0 := by cases N <;> simp [away, hx]
  rw [z, zero_add] at t; simp only [hx, ite_true, sub_zero] at t
  rw [div_le_iff₀ hτ, div_mul_eq_mul_div, div_le_iff₀ q0] at t
  have h1 : (0 : ℝ) ≤ N - w := sub_nonneg.2 (by exact_mod_cast hN)
  have := mul_le_mul_of_nonneg_left (hc n y hy) h1
  linarith

/-- What is found from home on, booked at the moment one leaves home. -/
noncomputable def booked (L : Life H A O) (α : ℕ → H → A) (home : H → Prop) [DecidablePred home] (f : ℕ → H → ℝ) (n : ℕ) (x : H) : ℝ := if home x then round L α home f n x else 0

/-- The own way is its rounds. -/
theorem own_homes {f : ℕ → H → ℝ} : ∀ (n : ℕ) x, toll L α f n x = away L α home f n x + toll L α (booked L α home f) n x
  | 0, x => by simp [toll, away]
  | n + 1, x => by
    rw [toll, toll, away, booked, sum_congr rfl fun o _ => by rw [own_homes n (L.next x (α n x) o)]]
    simp only [mul_add, sum_add_distrib]
    split_ifs
    · rw [round]; ring
    · ring
end First

section Homes
variable {H A O : Type*} [Fintype O] [Fintype A] [Nonempty A] [DecidableEq A] {L : Life H A O} {α σ : ℕ → H → A} {ε : ℝ} {h0 : 0 ≤ ε} {h1 : ε ≤ 1} {home : H → Prop} [DecidablePred home]

/-- **The other's way, by the homes it comes to**: no more than `(|A| / ε) ^ h` times what the own way would find on a round from each. `one_round` puts the worst round for each act. -/
theorem by_homes {b : ℕ → H → ℕ} (hb : Between L α σ home b) {h : ℕ} (hh : ∀ n x, b n x ≤ h) (hε : 0 < ε) {f : ℕ → H → ℝ} (hf : ∀ n x, 0 ≤ f n x) : ∀ (n : ℕ) x,
    toll (shake L ε h0 h1) σ f n x ≤ (Fintype.card A / ε) ^ b n x * away (shake L ε h0 h1) α home f n x + (Fintype.card A / ε) ^ h * toll (shake L ε h0 h1) σ (booked (shake L ε h0 h1) α home f) n x
  | 0, x => by simp [toll, away]
  | n + 1, x => by
    have hA1 : (1 : ℝ) ≤ Fintype.card A := by exact_mod_cast Fintype.card_pos
    have r1 : (1 : ℝ) ≤ Fintype.card A / ε := by rw [one_le_div hε]; linarith
    set r : ℝ := Fintype.card A / ε
    set S := shake L ε h0 h1
    set F := booked S α home f with hF
    have h2 : ∑ y, S.p x (σ n x) y * toll S σ f n (S.next x (σ n x) y) ≤ ∑ y, S.p x (σ n x) y * (r ^ b n (S.next x (σ n x) y) * away S α home f n (S.next x (σ n x) y)) + r ^ h * ∑ y, S.p x (σ n x) y * toll S σ F n (S.next x (σ n x) y) := by
      refine (sum_le_sum fun y _ => mul_le_mul_of_nonneg_left (by_homes hb hh hε hf n _) (S.nn _ _ _)).trans (le_of_eq ?_)
      rw [mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun y _ => by ring
    have h3 := one_act (h0 := h0) (h1 := h1) hε (away_nonneg (L := S) (α := α) (home := home) hf n) (fun y hy => by cases n <;> simp [away, hy]) (u := b n) (B := b (n + 1) x) (a := σ n x) (a' := α n x) (hb.keep n x) (hb.count n x)
    have h4 : f n x ≤ r ^ b (n + 1) x * f n x := le_mul_of_one_le_left (hf _ _) (one_le_pow₀ r1)
    have e : toll S σ F (n + 1) x = F n x + ∑ y, S.p x (σ n x) y * toll S σ F n (S.next x (σ n x) y) := rfl
    have h5 : toll S σ f (n + 1) x ≤ r ^ b (n + 1) x * round S α home f n x + r ^ h * ∑ y, S.p x (σ n x) y * toll S σ F n (S.next x (σ n x) y) := by rw [toll, round, mul_add]; linarith
    refine h5.trans ?_
    rw [e, away, mul_add, hF, booked]; split_ifs with hx
    · have r0 : 0 ≤ round S α home f n x := add_nonneg (hf _ _) (sum_nonneg fun _ _ => mul_nonneg (S.nn _ _ _) (away_nonneg hf n _))
      have := mul_le_mul_of_nonneg_right (pow_le_pow_right₀ r1 (hh (n + 1) x)) r0
      linarith
    · rw [round]; linarith

/-- How often one is at home with the value `μ`. -/
noncomputable def homes_at {M : Type*} [DecidableEq M] (S : Life H A (A × O)) (τ : ℕ → H → A) (home : H → Prop) [DecidablePred home] (k : ℕ → H → M) (N : ℕ) (x : H) (μ : M) : ℝ := toll S τ (fun n y => if home y ∧ k n y = μ then 1 else 0) N x

/-- **Met again, at home and by value.** `C` for the values read at home; rounds from home alike, up to `q`, where the value is the same, on the two ways gone. -/
theorem homes {M : Type*} [Fintype M] [DecidableEq M] {b : ℕ → H → ℕ} (hb : Between L α σ home b) {h : ℕ} (hh : ∀ n x, b n x ≤ h) (hε : 0 < ε) {g : ℕ → H → ℝ} (g0 : ∀ n x, 0 ≤ g n x) {k : ℕ → H → M} {N : ℕ} {x : H} (hx : home x) {C q : ℝ} (C0 : 0 ≤ C)
    (hC : ∀ μ, homes_at (shake L ε h0 h1) σ home k N x μ ≤ C * homes_at (shake L ε h0 h1) α home k N x μ) {ρ : M → ℝ} (ρ0 : ∀ μ, 0 ≤ ρ μ)
    (up : ∀ n y, Way (shake L ε h0 h1) σ N x (n + 1) y → home y → round (shake L ε h0 h1) α home g n y ≤ ρ (k n y)) (lo : ∀ n y, Way (shake L ε h0 h1) α N x (n + 1) y → home y → ρ (k n y) ≤ q * round (shake L ε h0 h1) α home g n y) :
    toll (shake L ε h0 h1) σ g N x ≤ (Fintype.card A / ε) ^ h * (C * q * toll (shake L ε h0 h1) α g N x) := by
  have hA := card_pos' (A := A)
  set S := shake L ε h0 h1
  have z : away S α home g N x = 0 := by cases N <;> simp [away, hx]
  have t1 := by_homes (h0 := h0) (h1 := h1) hb hh hε g0 N x
  have t2 := own_homes (L := S) (α := α) (home := home) (f := g) N x
  rw [z, zero_add] at t2
  rw [z, mul_zero, zero_add] at t1
  refine t1.trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
  have key : ∀ τ : ℕ → H → A, toll S τ (fun n y => if home y then ρ (k n y) else 0) N x = ∑ μ, ρ μ * homes_at S τ home k N x μ := fun τ => by
    have : (fun n y => if home y then ρ (k n y) else 0) = fun n y => ∑ μ, ρ μ * if home y ∧ k n y = μ then 1 else 0 := by
      funext n y; by_cases hy : home y <;> simp [hy]
    rw [this, toll_sum]; exact sum_congr rfl fun μ _ => toll_mul (e := fun n y => if home y ∧ k n y = μ then 1 else 0) (ρ μ) N x
  have t3 : toll S σ (booked S α home g) N x ≤ ∑ μ, ρ μ * homes_at S σ home k N x μ := by
    rw [← key]; refine toll_le (fun n y hy => ?_) N x .start
    rw [booked]; split_ifs with hh; exacts [up n y hy hh, le_rfl]
  have t4 : ∑ μ, ρ μ * homes_at S α home k N x μ ≤ q * toll S α (booked S α home g) N x := by
    rw [← key, ← toll_mul]; refine toll_le (fun n y hy => ?_) N x .start
    rw [booked]; split_ifs with hh; exacts [lo n y hy hh, by simp]
  have t5 : ∑ μ, ρ μ * homes_at S σ home k N x μ ≤ C * ∑ μ, ρ μ * homes_at S α home k N x μ := by
    rw [mul_sum]; refine sum_le_sum fun μ _ => ?_
    have := mul_le_mul_of_nonneg_left (hC μ) (ρ0 μ); linarith
  rw [t2]
  have := mul_le_mul_of_nonneg_left t4 C0
  linarith
end Homes

/-! ### One slip -/

/-- Right always but at the first act of the life. -/
def slip : ℕ → ℕ × Bool → Bool := fun _ x => decide (x.1 ≠ 0)

/-- **One wrong act, and `inn_again` says next to nothing**, for any `ε`, `g` and `c` it allows: it leaves `2 / 5` an act, and nobody can lack more than `1 / 2`. (The slip costs `1 / 2` once.) -/
theorem one_slip {ε : ℝ} (hε : 0 < ε) (h1 : ε ≤ 1) {g : ℕ → ℕ × Bool → ℝ} (g0 : ∀ n x, 0 ≤ g n x) (hg : ∀ n x a, gain (shake inn ε hε.le h1) slip n x a ≤ g n x) {c : ℝ}
    (hc : ∀ n x, x.2 = false → round (shake inn ε hε.le h1) slip (fun x => x.2 = false) g n x ≤ c) : 2 / 5 ≤ ε / 2 + 2 / ε * c := by
  have h2 : gain (shake inn ε hε.le h1) slip 1 (0, false) true ≤ c := by
    refine (hg _ _ _).trans (le_trans ?_ (hc 1 (0, false) rfl))
    rw [round]
    exact le_add_of_nonneg_right (sum_nonneg fun _ _ => mul_nonneg ((shake inn ε hε.le h1).nn _ _ _) (away_nonneg g0 _ _))
  have h3 : gain (shake inn ε hε.le h1) slip 1 (0, false) true = (1 - ε) ^ 2 / 2 := by
    simp [gain, Ladder.price, earn, shake, inn, slip, gives, Fintype.sum_prod_type]; ring
  rw [h3] at h2
  have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ 2 / ε)
  have h5 : 2 / 5 ≤ ε / 2 + 2 / ε * ((1 - ε) ^ 2 / 2) := by
    have e : ε / 2 + 2 / ε * ((1 - ε) ^ 2 / 2) - 2 / 5 = (3 / 2 * ε ^ 2 - 12 / 5 * ε + 1) / ε := by field_simp; ring
    have : 0 ≤ (3 / 2 * ε ^ 2 - 12 / 5 * ε + 1) / ε := div_nonneg (by nlinarith [sq_nonneg (ε - 4 / 5)]) hε.le
    linarith
  linarith

/-! ### What has to come back to find the right act -/

section Values
variable {A M : Type*} [Fintype A] [DecidableEq A] [Fintype M] [DecidableEq M]

lemma redraw (μ : M) (F : (M → A) → ℕ) : ∑ θ, ∑ a, F (Function.update θ μ a) = Fintype.card A * ∑ θ, F θ := by
  have inv : Function.Involutive fun p : (M → A) × A => (Function.update p.1 μ p.2, p.1 μ) := fun p => by simp
  calc _ = ∑ p : (M → A) × A, F (Function.update p.1 μ p.2) := (Fintype.sum_prod_type _).symm
    _ = ∑ p : (M → A) × A, F p.1 := Equiv.sum_comp (inv.toPerm _) fun p : (M → A) × A => F p.1
    _ = _ := by rw [Fintype.sum_prod_type, mul_sum]; simp

/-- **The count is of different values.** Whatever values come, in whatever order, and whoever acts, though shown after each act what was right there: in the mean over all worlds the wrong acts are `1 - 1 / |A|` times the number of different values met, at least. `never_back` is the case of all different. -/
theorem first_times [Nonempty A] (x : ℕ → M) (does : ℕ → (M → A) → A) (sees : ∀ t θ θ', (∀ s < t, θ (x s) = θ' (x s)) → does t θ = does t θ') (N : ℕ) :
    (Fintype.card A - 1) * Fintype.card A ^ Fintype.card M * #(image x (range N)) ≤ Fintype.card A * ∑ θ, #{t ∈ range N | does t θ ≠ θ (x t)} := by
  set T := {t ∈ range N | ∀ s < t, x s ≠ x t} with hT
  have hD : #(image x (range N)) ≤ #T := by
    refine (card_le_card fun μ hμ => ?_).trans (card_image_le (f := x))
    obtain ⟨t, ht, rfl⟩ := mem_image.1 hμ
    have ex : ∃ s, x s = x t := ⟨t, rfl⟩
    refine mem_image.2 ⟨Nat.find ex, mem_filter.2 ⟨mem_range.2 ((Nat.find_min' ex rfl).trans_lt (mem_range.1 ht)), fun s hs h => Nat.find_min ex hs (h.trans (Nat.find_spec ex))⟩, Nat.find_spec ex⟩
  have one : ∀ t ∈ T, Fintype.card A * ∑ θ : M → A, (if does t θ ≠ θ (x t) then 1 else 0) = (Fintype.card A - 1) * Fintype.card A ^ Fintype.card M := fun t ht => by
    rw [← redraw (x t)]
    have : ∀ θ : M → A, ∑ a, (if does t (Function.update θ (x t) a) ≠ Function.update θ (x t) a (x t) then 1 else 0) = Fintype.card A - 1 := fun θ => by
      have e : ∀ a, does t (Function.update θ (x t) a) = does t θ := fun a => sees t _ _ fun s hs => Function.update_of_ne ((mem_filter.1 ht).2 s hs) _ _
      simp only [e, Function.update_self]
      rw [← card_filter, filter_ne, card_erase_of_mem (mem_univ _), card_univ]
    rw [sum_congr rfl fun θ _ => this θ]; simp [mul_comm]
  calc _ ≤ (Fintype.card A - 1) * Fintype.card A ^ Fintype.card M * #T := Nat.mul_le_mul_left _ hD
    _ = ∑ t ∈ T, Fintype.card A * ∑ θ : M → A, (if does t θ ≠ θ (x t) then 1 else 0) := by rw [sum_congr rfl one, sum_const, smul_eq_mul, mul_comm]
    _ ≤ ∑ t ∈ range N, Fintype.card A * ∑ θ : M → A, (if does t θ ≠ θ (x t) then 1 else 0) := sum_le_sum_of_subset (filter_subset _ _)
    _ = _ := by rw [← mul_sum, sum_comm]; congr 1; exact sum_congr rfl fun θ _ => (card_filter _ _).symm

/-- **Nothing comes back, and all is learned.** Every moment a place of its own, as in `never_back`, but one right act for all of them: who does what was right last is wrong once at most. -/
theorem one_rule (a a₀ : A) (n : ℕ) : (n : ℝ) ≤ fresh (fun _ => 1) (fun R => R.headD a₀) (n + 1) (fun _ => a) [] := by
  have : ∀ n R, fresh (fun _ => 1) (fun R => R.headD a₀) n (fun _ => a) (a :: R) = n := fun n => by
    induction n with
    | zero => intro R; simp [fresh]
    | succ n ih => intro R; rw [fresh, show Fin.tail (fun _ : Fin (n + 1) => a) = fun _ => a from rfl, ih]; simp; ring
  rw [fresh, show Fin.tail (fun _ : Fin (n + 1) => a) = fun _ => a from rfl, this]
  split_ifs <;> simp
end Values

end Checks
end MetAgain
end Bamdp

#print axioms Bamdp.MetAgain.Checks.as_at_first
#print axioms Bamdp.MetAgain.Checks.own_homes
#print axioms Bamdp.MetAgain.Checks.by_homes
#print axioms Bamdp.MetAgain.Checks.homes
#print axioms Bamdp.MetAgain.Checks.one_slip
#print axioms Bamdp.MetAgain.Checks.first_times
#print axioms Bamdp.MetAgain.Checks.one_rule
