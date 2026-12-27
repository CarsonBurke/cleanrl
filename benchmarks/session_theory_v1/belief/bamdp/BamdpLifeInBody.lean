import BamdpBodyShows

/-!
# A whole life in a body: learning, departures and use together

`BamdpPaidByDoubt` summed doubt and prices over a life of acts alone. Here it is done for any course of things: a place `ν` holds all there is so far (state, news, draws, what is known), `next ν o` is where it goes on outcome `o`, with weights `π ν o`. `X ν` is what is left to learn there.

* `along n G ν`: the mean sum of `G` over `n` turns from `ν`.
* `learns`: let what is left never grow, one turn leave at least `X / (1 + X)`, and turns with more than `x` left take `X` down in the mean by `κ X² / (1 + X)` and its `height` by `κ`. Then the mean sum of `X`, and of a price `P` for each turn with more than `x` left, is at most `n x + X / κ + ((P + 1) / κ) (height X - height (x / (1 + x)))`.
* `by_looks`: all of that holds, with `κ / D` for `κ`, where what is known grows by the look `φ ν o` of each turn, at most 1 long and with spread at least `κ` each way while more than `x` is left. `BamdpBodyShows.both` gives such spread for a body with noise and ANY use.
* `whole`: for hidden bodies `h` with weights `q`: let a turn lose at most what use loses, `U`, and `P` if it departs (`BamdpPriceInBody.price`), and use lose over the life, in the mean, at most `c` for each unit of doubt (`near`). Then all that is lost is at most `c` times the bound of `learns` with `P / c` for the price.

**Reading.** With `x` fit to the life this is of the order `√(c T (P + c) D / κ)`, and logs, once the life is long: exploring that ends when little is left to learn costs less and less a turn, in a body with states too. What the body brings in is `κ` (how fast looks show all of it, use against), `P` (the bend of the value to go) and `c` (what not knowing costs by way of use).

## Limits

* `near` is the piece that is asked for. By hand: if the best act moves by at most `K` times the error in what is hidden, and the gap bends by at most `b`, use that acts best by its belief loses at most `(b / 2) K²` times the error squared, whose mean is the doubt. Where the best act jumps with what is hidden, as where one way of moving takes over from another, this fails, and `near` with it.
* That a life in a body is such a course, a turn being the body's noise and then the draw, with `BamdpBodyShows.both` for `seen` and `BamdpPriceInBody.price` for `pay`, is by hand.
* That it ends at `x` is a way to prove how little exploring need cost, not a part to build in.
* Every turn must show all ways (`BamdpBodyShows`, a body with noise). For blocks of turns (`BamdpReached`) the sum isn't done here.
* Next state linear in known looks `φ` of state and act, looks at most 1 long.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace LifeInBody
open Drawn LessToLearn PaidByDoubt

variable {N O : Type*} [Fintype O]

/-- The mean sum of `G` over `n` turns. -/
def along (π : N → O → ℝ) (next : N → O → N) (G : N → ℝ) : ℕ → N → ℝ
  | 0, _ => 0
  | n + 1, ν => G ν + ∑ o, π ν o * along π next G n (next ν o)

variable {π : N → O → ℝ} {next : N → O → N}

lemma along_mono (π0 : ∀ ν o, 0 ≤ π ν o) {G H : N → ℝ} (h : ∀ ν, G ν ≤ H ν) : ∀ n ν, along π next G n ν ≤ along π next H n ν
  | 0, _ => le_rfl
  | n + 1, ν => add_le_add (h ν) (sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (along_mono π0 h n _) (π0 ν o))

lemma along_add (G H : N → ℝ) : ∀ n ν, along π next (fun ν => G ν + H ν) n ν = along π next G n ν + along π next H n ν
  | 0, _ => by simp [along]
  | n + 1, ν => by simp only [along, along_add G H n, mul_add, sum_add_distrib]; ring

lemma along_mul (c : ℝ) (G : N → ℝ) : ∀ n ν, along π next (fun ν => c * G ν) n ν = c * along π next G n ν
  | 0, _ => by simp [along]
  | n + 1, ν => by simp only [along, along_mul c G n, mul_add, mul_sum]; congr 1; exact sum_congr rfl fun _ _ => by ring

/-- A price for each turn with more than `x` left. -/
noncomputable def toll (X : N → ℝ) (x P : ℝ) (ν : N) : ℝ := open Classical in if x < X ν then P else 0

/-- **Doubt and prices over a life**, any course of things. -/
theorem learns (π0 : ∀ ν o, 0 ≤ π ν o) (π1 : ∀ ν, ∑ o, π ν o = 1) {X : N → ℝ} (X0 : ∀ ν, 0 < X ν) {x κ P : ℝ} (x0 : 0 < x) (κ0 : 0 < κ) (P0 : 0 ≤ P)
    (less : ∀ ν o, X (next ν o) ≤ X ν) (leaves : ∀ ν o, x < X ν → X ν / (1 + X ν) ≤ X (next ν o))
    (falls : ∀ ν, x < X ν → ∑ o, π ν o * X (next ν o) ≤ X ν - κ * (X ν ^ 2 / (1 + X ν))) (steps : ∀ ν, x < X ν → ∑ o, π ν o * height (X (next ν o)) ≤ height (X ν) - κ) :
    ∀ n ν, (X ν ≤ x → along π next (fun ν => X ν + toll X x P ν) n ν ≤ n * x) ∧
      (x < X ν → along π next (fun ν => X ν + toll X x P ν) n ν ≤ n * x + X ν / κ + (P + 1) / κ * (height (X ν) - height (x / (1 + x))))
  | 0, ν => by
    refine ⟨fun _ => by simp [along], fun h => ?_⟩
    have y : x / (1 + x) ≤ X ν := (div_le_self x0.le (by linarith)).trans h.le
    have := height_mono (by positivity) y
    have : 0 ≤ (P + 1) / κ * (height (X ν) - height (x / (1 + x))) := mul_nonneg (by positivity) (by linarith)
    have : 0 ≤ X ν / κ := div_nonneg (X0 ν).le κ0.le
    simp only [along]; push_cast; linarith
  | n + 1, ν => by
    have ih := learns π0 π1 X0 x0 κ0 P0 less leaves falls steps n
    constructor
    · intro h
      have a := sum_le_sum fun o (_ : o ∈ (univ : Finset O)) => mul_le_mul_of_nonneg_left ((ih (next ν o)).1 ((less ν o).trans h)) (π0 ν o)
      rw [← sum_mul, π1, one_mul] at a
      simp only [along, toll, ite_eq_right (not_lt.2 h)]
      push_cast
      simp only [toll] at a
      linarith
    · intro h
      set y := x / (1 + x) with hy
      set K := (P + 1) / κ with hK
      have K0 : 0 ≤ K := by positivity
      have nx : ∀ o, along π next (fun ν => X ν + toll X x P ν) n (next ν o) ≤ n * x + X (next ν o) / κ + K * (height (X (next ν o)) - height y) := fun o => by
        by_cases g : x < X (next ν o)
        · exact (ih _).2 g
        · have l1 : y ≤ X (next ν o) := by
            refine le_trans ?_ (leaves ν o h)
            have := X0 ν
            rw [hy, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
          have l2 := height_mono (by positivity) l1
          have : 0 ≤ K * (height (X (next ν o)) - height y) := mul_nonneg K0 (by linarith)
          have : 0 ≤ X (next ν o) / κ := div_nonneg (X0 _).le κ0.le
          have := (ih _).1 (not_lt.1 g)
          linarith
      have a := sum_le_sum fun o (_ : o ∈ (univ : Finset O)) => mul_le_mul_of_nonneg_left (nx o) (π0 ν o)
      have e : ∀ o, π ν o * (n * x + X (next ν o) / κ + K * (height (X (next ν o)) - height y)) = π ν o * (n * x - K * height y) + 1 / κ * (π ν o * X (next ν o)) + K * (π ν o * height (X (next ν o))) := fun o => by ring
      rw [sum_congr rfl fun o _ => e o, sum_add_distrib, sum_add_distrib, ← sum_mul, π1, ← mul_sum, ← mul_sum] at a
      have b1 := mul_le_mul_of_nonneg_left (falls ν h) (by positivity : 0 ≤ 1 / κ)
      have b2 := mul_le_mul_of_nonneg_left (steps ν h) K0
      have c1 : 1 / κ * (X ν - κ * (X ν ^ 2 / (1 + X ν))) = X ν / κ - X ν ^ 2 / (1 + X ν) := by field_simp
      have c2 : K * (height (X ν) - κ) = K * height (X ν) - (P + 1) := by rw [hK]; field_simp
      have c3 : X ν - X ν ^ 2 / (1 + X ν) ≤ 1 := by
        have h0 := X0 ν
        have : X ν - X ν ^ 2 / (1 + X ν) = X ν / (1 + X ν) := by field_simp; ring
        rw [this, div_le_one (by linarith)]; linarith
      rw [c1] at b1; rw [c2] at b2
      have t : toll X x P ν = P := by simp only [toll]; rw [ite_eq_left h]
      simp only [along]
      rw [t]; push_cast; linarith

variable {d : Type*} [Fintype d] [DecidableEq d]

/-- **Where what is known grows by looks.** -/
theorem by_looks [Nonempty d] (π0 : ∀ ν o, 0 ≤ π ν o) (π1 : ∀ ν, ∑ o, π ν o = 1) {R : N → Matrix d d ℝ} (hR : ∀ ν, (R ν).PosDef) {φ : N → O → d → ℝ} (grows : ∀ ν o, R (next ν o) = R ν + one (φ ν o))
    {x κ P : ℝ} (x0 : 0 < x) (κ0 : 0 < κ) (P0 : 0 ≤ P) (short : ∀ ν, x < total (R ν) → ∀ o, φ ν o ⬝ᵥ φ ν o ≤ 1)
    (seen : ∀ ν, x < total (R ν) → ∀ y, κ * (y ⬝ᵥ y) ≤ ∑ o, π ν o * ((φ ν o - ∑ r, π ν r • φ ν r) ⬝ᵥ y) ^ 2) (n : ℕ) (ν : N) (much : x < total (R ν)) :
    along π next (fun ν => total (R ν) + toll (fun ν => total (R ν)) x P ν) n ν
      ≤ n * x + total (R ν) / (κ / Fintype.card d) + (P + 1) / (κ / Fintype.card d) * (height (total (R ν)) - height (x / (1 + x))) := by
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  refine (learns (X := fun ν => total (R ν)) π0 π1 (fun ν => sum_pos (fun i _ => FastThenSlow.way_pos (hR ν) i) univ_nonempty) x0 (by positivity) P0 (fun ν o => ?_) (fun ν o h => ?_) (fun ν h => ?_) (fun ν h => ?_) n ν).2 much
  · simp only [grows]; exact AnyLife.total_one (hR ν) _
  · simp only [grows]; exact PaidByDoubt.leaves (hR ν) (short ν h o)
  · simp only [grows]; exact (BodyShows.turn (hR ν) (π0 ν) (π1 ν) κ0.le (seen ν h) (short ν h)).1
  · simp only [grows]; exact (BodyShows.turn (hR ν) (π0 ν) (π1 ν) κ0.le (seen ν h) (short ν h)).2

/-- **All that is lost**, over hidden bodies `h`. -/
theorem whole {H : Type*} [Fintype H] {q : H → ℝ} (q0 : ∀ h, 0 ≤ q h) (q1 : ∑ h, q h = 1) {π : H → N → O → ℝ} {next : H → N → O → N} (π0 : ∀ h ν o, 0 ≤ π h ν o) {X : H → N → ℝ} {lost U : H → N → ℝ} {x P c : ℝ} (c0 : 0 < c) {n : ℕ} {ν : H → N}
    (pay : ∀ h μ, lost h μ ≤ U h μ + toll (X h) x P μ) (near : ∑ h, q h * along (π h) (next h) (U h) n (ν h) ≤ c * ∑ h, q h * along (π h) (next h) (X h) n (ν h))
    {M : ℝ} (learned : ∀ h, along (π h) (next h) (fun μ => X h μ + toll (X h) x (P / c) μ) n (ν h) ≤ M) :
    ∑ h, q h * along (π h) (next h) (lost h) n (ν h) ≤ c * M := by
  have e : ∀ h μ, toll (X h) x P μ = c * toll (X h) x (P / c) μ := fun h μ => by
    unfold toll; split_ifs
    · field_simp
    · simp
  have a : ∀ h, along (π h) (next h) (lost h) n (ν h) ≤ along (π h) (next h) (U h) n (ν h) + c * along (π h) (next h) (toll (X h) x (P / c)) n (ν h) := fun h => by
    refine (along_mono (π0 h) (pay h) n _).trans (le_of_eq ?_)
    rw [along_add, show toll (X h) x P = fun μ => c * toll (X h) x (P / c) μ from funext (e h), along_mul]
  have b := sum_le_sum fun h (_ : h ∈ (univ : Finset H)) => mul_le_mul_of_nonneg_left (a h) (q0 h)
  have l := sum_le_sum fun h (_ : h ∈ (univ : Finset H)) => mul_le_mul_of_nonneg_left (learned h) (q0 h)
  rw [← sum_mul, q1, one_mul] at l
  have l' : ∑ h, q h * along (π h) (next h) (X h) n (ν h) + ∑ h, q h * along (π h) (next h) (toll (X h) x (P / c)) n (ν h) ≤ M := by
    rw [← sum_add_distrib]
    refine le_trans (le_of_eq (sum_congr rfl fun h _ => ?_)) l
    rw [← mul_add]; exact congrArg _ (along_add (X h) (toll (X h) x (P / c)) n (ν h)).symm
  simp only [mul_add, sum_add_distrib] at b
  have s : ∑ h, q h * (c * along (π h) (next h) (toll (X h) x (P / c)) n (ν h)) = c * ∑ h, q h * along (π h) (next h) (toll (X h) x (P / c)) n (ν h) := by
    rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
  rw [s] at b
  have := mul_le_mul_of_nonneg_left l' c0.le
  linarith

end LifeInBody
end Bamdp
#print axioms Bamdp.LifeInBody.learns
#print axioms Bamdp.LifeInBody.by_looks
#print axioms Bamdp.LifeInBody.whole
