import BamdpLossToGo

/-!
# A ladder of critics

`LossToGo` prices an act by what it gives away in the true world. Any critic `Φ` over the record will do in its place: the price of an act is the mean, by the posterior, of its temporal difference error with the sign turned, `Φ - pay - Φ(next)`. A life shows one draw of it, and only for the acts taken.
What is then left to learn, `U`, has the same kind of Bellman equation, and `Φ - U` is a critic again. So the value of acting over a record is a sum of pieces, `V = Φ - U₀ - U₁ - …`, each piece the loss to go of the temporal difference errors of the ones before. No discount. Rate, claims and second head aren't named, but they are for learning from draws without the posterior, which is given here; the rate is still there as the slope of the pieces in `n`.

* `rung`: if `U` fits up to a factor `κ` (`Fits`), at most `1 - 1/κ` of the way to the best agent's value is left.
* `ladder`: so after `k` pieces at most `(1 - 1/κ)^k` of it, and the agent that acts by the next piece loses at most `κ - 1` times that. The first gap grows with the life, from `start` like `N (M - rate)`, so a loss that doesn't takes about `log N / log(κ / (κ - 1))` pieces. That can't be bettered (`UntilWrongLadder.tight`). No number of worlds in it.
* `ladder_bayes`: the same for a BAMDP, `Life` with the exact posterior (`bayes`), against any agent.
* `fits_of`: a piece fits if its Bellman error is at most the part `ε` of the price, `κ = (1 + ε) / (1 - ε)`. `start`: the first critic may be `n M`, `M` the best pay.

What it does not say.
* That the pieces are easier than the whole. Pieces that fit always exist, but made from the exact solution (`UntilWrongLadder.always`), and a piece that fits is what is left up to `κ` (`between`), so later ones ask for ever finer accuracy. `Fits` is a Bellman equation with a minimum over acts, up to a factor, and is asked for at every record. A function class may stop giving pieces that fit; then the ladder stops there. Where the price is near nought the error must be too: an error `e` an act costs up to `2 κ N e`, and `N e` can't be avoided (`slip`, `slip_needed`).
* That one's own life would show a bad fit. `below` may fail at an act never taken alone, all errors along the life are then nought, and the agent loses at every act for good (`unseen`). Errors in `pays` count along one's own life only, errors in `below` along the best agent's (`tolls`).
* Chance. The price is a mean over the posterior; one life shows single draws of it. The pieces shrink, chance in the draws doesn't.
* That the memory is the record. A lossy one is a `Life` only if what it keeps foretells pay and its own next state.
* How to find the acts.
Not new in kind: a potential changes no comparison of agents (Ng, Harada, Russell 1999), Bellman inequalities up to a factor (Lincoln, Rantzer 2006), critics fitted to the Bellman errors of the ones before (Parr et al. 2007; boosted fitted Q-iteration, Tosatto et al. 2017). There a rung gains by the discount; here there is none, and the gain comes from errors measured against the price.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace Ladder

/-- What an agent lives in, seen from its own record `h`: the chance of each outcome of an act, by its own belief, what it pays, and the record after it. -/
structure Life (H A O : Type*) [Fintype O] where
  p : H → A → O → ℝ
  next : H → A → O → H
  pay : H → A → O → ℝ
  nn : ∀ h a o, 0 ≤ p h a o
  one : ∀ h a, ∑ o, p h a o = 1

variable {H A O : Type*} [Fintype O] (L : Life H A O)

/-- Mean pay of agent `π` over the `n` acts that are left. -/
noncomputable def earn (π : ℕ → H → A) : ℕ → H → ℝ
  | 0, _ => 0
  | n + 1, h => ∑ o, L.p h (π n h) o * (L.pay h (π n h) o + earn π n (L.next h (π n h) o))

/-- **The price of an act by a critic `Φ`**: the mean of `Φ - pay - Φ(next)`, its temporal difference error with the sign turned. -/
noncomputable def price (Φ : ℕ → H → ℝ) (n : ℕ) (h : H) (a : A) : ℝ := Φ (n + 1) h - ∑ o, L.p h a o * (L.pay h a o + Φ n (L.next h a o))

/-- What an act takes off `U` in the mean. -/
noncomputable def drop (U : ℕ → H → ℝ) (n : ℕ) (h : H) (a : A) : ℝ := U (n + 1) h - ∑ o, L.p h a o * U n (L.next h a o)

/-- `Φ` is nothing at the end of life, and no act beats it. -/
def Top (Φ : ℕ → H → ℝ) : Prop := (∀ h, Φ 0 h = 0) ∧ ∀ n h a, 0 ≤ price L Φ n h a

/-- **`U` fits what `Φ` leaves, up to `κ`**: no act is cheaper than what it takes off `U`, and `π`'s acts are at most `κ` times dearer. -/
structure Fits (Φ U : ℕ → H → ℝ) (κ : ℝ) (π : ℕ → H → A) : Prop where
  last : ∀ h, U 0 h = 0
  below : ∀ n h a, drop L U n h a ≤ price L Φ n h a
  pays : ∀ n h, price L Φ n h (π n h) ≤ κ * drop L U n h (π n h)

variable {L} {Φ U : ℕ → H → ℝ} {κ ε : ℝ} {π σ : ℕ → H → A}

/-- The next critic's price is what was left of the last one's. -/
lemma price_sub (n h a) : price L (fun n h => Φ n h - U n h) n h a = price L Φ n h a - drop L U n h a := by
  have : ∑ o, L.p h a o * (L.pay h a o + (Φ n (L.next h a o) - U n (L.next h a o))) = ∑ o, L.p h a o * (L.pay h a o + Φ n (L.next h a o)) - ∑ o, L.p h a o * U n (L.next h a o) := by
    rw [← sum_sub_distrib]; exact sum_congr rfl fun o _ => by ring
  simp only [price, drop, this]; ring

lemma earn_le (h : Top L Φ) (σ : ℕ → H → A) : ∀ n x, earn L σ n x ≤ Φ n x
  | 0, x => (h.1 x).ge
  | n + 1, x => by
    have h1 := h.2 n x (σ n x)
    have h2 : earn L σ (n + 1) x ≤ ∑ o, L.p x (σ n x) o * (L.pay x (σ n x) o + Φ n (L.next x (σ n x) o)) :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (earn_le h σ n _)) (L.nn _ _ _)
    unfold price at h1; linarith

lemma earn_ge (h0 : ∀ x, Φ 0 x = 0) (h : Fits L Φ U κ π) : ∀ n x, Φ n x - κ * U n x ≤ earn L π n x
  | 0, x => by simp [h0, h.last, earn]
  | n + 1, x => by
    have h1 := h.pays n x
    have h2 : ∑ o, L.p x (π n x) o * (L.pay x (π n x) o + (Φ n (L.next x (π n x) o) - κ * U n (L.next x (π n x) o))) ≤ earn L π (n + 1) x :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (earn_ge h0 h n _)) (L.nn _ _ _)
    have h3 : ∑ o, L.p x (π n x) o * (L.pay x (π n x) o + (Φ n (L.next x (π n x) o) - κ * U n (L.next x (π n x) o))) =
        ∑ o, L.p x (π n x) o * (L.pay x (π n x) o + Φ n (L.next x (π n x) o)) - κ * ∑ o, L.p x (π n x) o * U n (L.next x (π n x) o) := by
      rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun o _ => by ring
    unfold price drop at h1; linarith

/-- What is left over is a critic no act beats. -/
lemma Fits.top (hΦ : Top L Φ) (h : Fits L Φ U κ π) : Top L fun n x => Φ n x - U n x :=
  ⟨fun x => by simp [hΦ.1, h.last], fun n x a => by rw [price_sub]; exact sub_nonneg.2 (h.below n x a)⟩

section Best
variable [Fintype A] [Nonempty A]

variable (L) in
/-- The most any agent can earn: the Bellman equation over the record. -/
noncomputable def best : ℕ → H → ℝ
  | 0 => fun _ => 0
  | n + 1 => fun h => univ.sup' univ_nonempty fun a => ∑ o, L.p h a o * (L.pay h a o + best n (L.next h a o))

lemma best_top : Top L (best L) := ⟨fun _ => rfl, fun n h a => sub_nonneg.2 (by rw [best]; exact le_sup' (fun a => ∑ o, L.p h a o * (L.pay h a o + best L n (L.next h a o))) (mem_univ a))⟩

lemma best_le (h : Top L Φ) : ∀ n x, best L n x ≤ Φ n x
  | 0, x => (h.1 x).ge
  | n + 1, x => by
    rw [best]
    refine sup'_le _ _ fun a _ => ?_
    have h1 := h.2 n x a
    have h2 : ∑ o, L.p x a o * (L.pay x a o + best L n (L.next x a o)) ≤ ∑ o, L.p x a o * (L.pay x a o + Φ n (L.next x a o)) :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (best_le h n _)) (L.nn _ _ _)
    unfold price at h1; linarith

theorem best_met : ∃ π, ∀ n x, earn L π n x = best L n x := by
  have hex : ∀ n x, ∃ a, best L (n + 1) x = ∑ o, L.p x a o * (L.pay x a o + best L n (L.next x a o)) := fun n x => by
    obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) fun a => ∑ o, L.p x a o * (L.pay x a o + best L n (L.next x a o))
    exact ⟨a, by rw [best]; exact ha⟩
  choose π hπ using hex
  refine ⟨π, fun n => ?_⟩
  induction n with
  | zero => exact fun x => rfl
  | succ n ih => intro x; rw [hπ, earn]; exact sum_congr rfl fun o _ => by rw [ih]

/-- **One rung.** `Φ - U` is still above what the best agent earns, and only `1 - 1/κ` of the way is left; `π` earns the most there is but for `κ - 1` times the way. -/
theorem rung (hκ : 0 < κ) (hΦ : Top L Φ) (h : Fits L Φ U κ π) (n x) :
    Φ n x - U n x - best L n x ≤ (1 - 1 / κ) * (Φ n x - best L n x) ∧ best L n x - earn L π n x ≤ (κ - 1) * U n x := by
  have h1 := (earn_ge hΦ.1 h n x).trans (earn_le best_top π n x)
  have h2 := best_le (h.top hΦ) n x
  refine ⟨?_, by linarith [earn_ge hΦ.1 h n x]⟩
  have h3 : (Φ n x - best L n x) / κ ≤ U n x := (div_le_iff₀ hκ).2 (by linarith)
  have : (1 - 1 / κ) * (Φ n x - best L n x) = Φ n x - best L n x - (Φ n x - best L n x) / κ := by ring
  linarith

/-- The critic after `k` pieces. -/
def after (Φ : ℕ → H → ℝ) (U : ℕ → ℕ → H → ℝ) : ℕ → ℕ → H → ℝ
  | 0 => Φ
  | k + 1 => fun n x => after Φ U k n x - U k n x

lemma after_eq (U : ℕ → ℕ → H → ℝ) : ∀ k n x, after Φ U k n x = Φ n x - ∑ i ∈ range k, U i n x
  | 0, n, x => by simp [after]
  | k + 1, n, x => by simp only [after]; rw [after_eq U k, sum_range_succ]; ring

/-- **The ladder.** Each piece need only fit up to a factor `κ` the errors of the pieces before it. After `k` pieces the critic is above the best there is by at most `(1 - 1/κ)^k` of where it began,
and the agent that acts by the next piece falls short of the best agent by at most `(κ - 1) (1 - 1/κ)^k` of it. No number of worlds, no discount; the length of life is in where it began. -/
theorem ladder {U : ℕ → ℕ → H → ℝ} {π : ℕ → ℕ → H → A} (hκ : 1 ≤ κ) (hΦ : Top L Φ) (h : ∀ k, Fits L (after Φ U k) (U k) κ (π k)) (k n x) :
    best L n x ≤ after Φ U k n x ∧ after Φ U k n x - best L n x ≤ (1 - 1 / κ) ^ k * (Φ n x - best L n x) ∧
      best L n x - earn L (π k) n x ≤ (κ - 1) * ((1 - 1 / κ) ^ k * (Φ n x - best L n x)) := by
  have h0 : 0 < κ := by linarith
  have hT : ∀ k, Top L (after Φ U k) := fun k => by
    induction k with
    | zero => exact hΦ
    | succ k ih => exact (h k).top ih
  have hq : 0 ≤ 1 - 1 / κ := sub_nonneg.2 ((div_le_one h0).2 hκ)
  have hk : after Φ U k n x - best L n x ≤ (1 - 1 / κ) ^ k * (Φ n x - best L n x) := by
    induction k with
    | zero => simp [after]
    | succ k ih =>
      have h1 := (rung h0 (hT k) (h k) n x).1
      have h2 := mul_le_mul_of_nonneg_left ih hq
      rw [pow_succ']; simp only [after]; linarith
  refine ⟨best_le (hT k) n x, hk, (rung h0 (hT k) (h k) n x).2.trans (mul_le_mul_of_nonneg_left ?_ (by linarith))⟩
  have := best_le ((h k).top (hT k)) n x
  linarith
end Best

/-- **What a learned piece must do**: be off by at most the part `ε` of the price, at the acts there are and at the act chosen. Then `V / (1 + ε)` fits up to `(1 + ε) / (1 - ε)`. -/
theorem fits_of {V : ℕ → H → ℝ} (h0 : 0 ≤ ε) (h1 : ε < 1) (hl : ∀ x, V 0 x = 0) (ha : ∀ n x a, drop L V n x a ≤ (1 + ε) * price L Φ n x a)
    (hp : ∀ n x, (1 - ε) * price L Φ n x (π n x) ≤ drop L V n x (π n x)) : Fits L Φ (fun n x => V n x / (1 + ε)) ((1 + ε) / (1 - ε)) π := by
  have e : ∀ n x a, drop L (fun n x => V n x / (1 + ε)) n x a = drop L V n x a / (1 + ε) := fun n x a => by
    have : ∑ o, L.p x a o * (V n (L.next x a o) / (1 + ε)) = (∑ o, L.p x a o * V n (L.next x a o)) / (1 + ε) := by rw [sum_div]; exact sum_congr rfl fun o _ => by ring
    simp only [drop, this]; ring
  have p1 : 0 < 1 + ε := by linarith
  have p2 : 0 < 1 - ε := by linarith
  refine ⟨fun x => by simp [hl], fun n x a => by rw [e]; exact (div_le_iff₀ p1).2 (by linarith [ha n x a]), fun n x => ?_⟩
  rw [e, show (1 + ε) / (1 - ε) * (drop L V n x (π n x) / (1 + ε)) = drop L V n x (π n x) / (1 - ε) by field_simp]
  exact (le_div_iff₀ p2).2 (by linarith [hp n x])

/-- A first critic that always does: `n` acts at the best pay there is. -/
lemma start {M : ℝ} (h : ∀ x a o, L.pay x a o ≤ M) : Top L fun n _ => n * M := by
  refine ⟨fun x => by simp, fun n x a => ?_⟩
  have h1 : ∑ o, L.p x a o * (L.pay x a o + n * M) ≤ ∑ o, L.p x a o * (M + n * M) := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add (h _ _ _) le_rfl) (L.nn _ _ _)
  rw [← sum_mul, L.one] at h1
  simp only [price]; push_cast; linarith

section Bayes
open UntilWrong (Step World tot tot_cons)
open PriceOfNats
open SecondHead (Claims)
variable {X Θ : Type*} [Fintype Θ] (w : Θ → World X A O) (ρ : Θ → ℝ)

open Classical in
/-- The Bayes-adaptive problem as a `Life`: a record and a place, outcomes drawn from a world of the posterior (from the prior after a record that can't come). -/
noncomputable def bayes (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) : Life (List (Step X A) × X) A (Θ × O) where
  p h a q := (if 0 < whole w ρ h.1 then post w ρ h.1 q.1 else ρ q.1) * (w q.1).p h.2 a q.2
  next h a q := ((w q.1).step h.2 a q.2 :: h.1, ((w q.1).step h.2 a q.2).y)
  pay h a q := ((w q.1).step h.2 a q.2).r
  nn h a q := mul_nonneg (by split_ifs with h1; exacts [div_nonneg (mass_nonneg hρ _ _) h1.le, hρ _]) ((w q.1).pos _ _ _)
  one h a := by
    rw [Fintype.sum_prod_type]
    simp only [← mul_sum, (w _).one, mul_one]
    split_ifs with h1
    · simp only [post, ← sum_div]; exact div_self h1.ne'
    · exact hρ1

variable {w ρ} {R : List (Step X A)}

/-- One act from a record that can come, summed over worlds. -/
lemma act_sum (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (hR : 0 < whole w ρ R) (x a) (V : List (Step X A) × X → ℝ) :
    whole w ρ R * ∑ q, (bayes w ρ hρ hρ1).p (R, x) a q * ((bayes w ρ hρ hρ1).pay (R, x) a q + V ((bayes w ρ hρ hρ1).next (R, x) a q)) =
      ∑ θ, mass w ρ R θ * ∑ o, (w θ).p x a o * (((w θ).step x a o).r + V ((w θ).step x a o :: R, ((w θ).step x a o).y)) := by
  rw [Fintype.sum_prod_type, mul_sum]
  refine sum_congr rfl fun θ _ => ?_
  rw [← whole_post hρ, mul_assoc, mul_sum (s := univ) (a := post w ρ R θ)]
  exact congrArg _ (sum_congr rfl fun o _ => by simp only [bayes, hR, ite_true]; ring)

/-- What an agent earns in that life is its mean pay by the prior, over worlds and chance. -/
lemma on_earn (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {N : ℕ} {σ : ℕ → List (Step X A) × X → A} {π : List (Step X A) → X → A} (hσ : ∀ n R x, n + 1 + R.length = N → π R x = σ n (R, x)) :
    ∀ n R x, n + R.length = N → on w ρ π (fun _ => tot fun s => s.r) n R x = ∑ θ, mass w ρ R θ * tot (fun s => s.r) R + whole w ρ R * earn (bayes w ρ hρ hρ1) σ n (R, x)
  | 0, R, x, _ => by simp [on, World.mean, earn]
  | n + 1, R, x, hN => by
    by_cases hR : 0 < whole w ρ R
    · rw [on_succ, sum_congr rfl fun s _ => on_earn hρ hρ1 hσ n (s :: R) s.y (by rw [List.length_cons]; omega)]
      have e : ∀ s : Step X A, ∑ θ, mass w ρ (s :: R) θ * tot (fun s => s.r) (s :: R) + whole w ρ (s :: R) * earn (bayes w ρ hρ hρ1) σ n (s :: R, s.y) =
          ∑ θ, mass w ρ (s :: R) θ * (tot (fun s => s.r) (s :: R) + earn (bayes w ρ hρ hρ1) σ n (s :: R, s.y)) := fun s => by simp only [whole, mul_add, sum_add_distrib, sum_mul]
      simp only [e]
      rw [← split x (π R x) R fun θ s => tot (fun s => s.r) (s :: R) + earn (bayes w ρ hρ hρ1) σ n (s :: R, s.y), earn, ← hσ n R x (by omega), act_sum hρ hρ1 hR, ← sum_add_distrib]
      refine sum_congr rfl fun θ _ => ?_
      have e2 : ∀ o, (w θ).p x (π R x) o * (tot (fun s => s.r) ((w θ).step x (π R x) o :: R) + earn (bayes w ρ hρ hρ1) σ n ((w θ).step x (π R x) o :: R, ((w θ).step x (π R x) o).y)) =
          (w θ).p x (π R x) o * tot (fun s => s.r) R + (w θ).p x (π R x) o * (((w θ).step x (π R x) o).r + earn (bayes w ρ hρ hρ1) σ n ((w θ).step x (π R x) o :: R, ((w θ).step x (π R x) o).y)) := fun o => by rw [tot_cons]; ring
      simp only [e2, sum_add_distrib, ← sum_mul, (w θ).one, one_mul, mul_add]
    · rw [on_dead hρ hR]
      have hw : whole w ρ R = 0 := le_antisymm (not_lt.1 hR) (sum_nonneg fun θ _ => mass_nonneg hρ θ R)
      have hm : ∀ θ, mass w ρ R θ = 0 := fun θ => (sum_eq_zero_iff_of_nonneg fun θ _ => mass_nonneg hρ θ R).1 hw θ (mem_univ θ)
      simp [hw, hm]

/-- What an agent is paid in a life of `N` acts, in the mean over the prior and chance. -/
noncomputable def paid (w : Θ → World X A O) (ρ : Θ → ℝ) (π : List (Step X A) → X → A) (x₀ : X) (N : ℕ) : ℝ := bar w ρ π x₀ (fun _ => tot fun s => s.r) N

lemma paid_eq (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) (x₀ : X) {N : ℕ} {σ : ℕ → List (Step X A) × X → A} {π : List (Step X A) → X → A} (hσ : ∀ n R x, n + 1 + R.length = N → π R x = σ n (R, x)) :
    paid w ρ π x₀ N = earn (bayes w ρ hρ hρ1) σ N ([], x₀) := by
  have := on_earn (w := w) (ρ := ρ) (π := π) (σ := σ) hρ hρ1 hσ N [] x₀ (by simp)
  simpa [paid, bar, on, mass, whole, hρ1] using this

/-- **The ladder against the Bayes-optimal agent.** With the exact posterior for the chances, the agent that acts by piece `k` is paid what any agent is paid at least, but for `(κ - 1) (1 - 1/κ)^k` times what the first critic was too high by. -/
theorem ladder_bayes [Fintype A] [Nonempty A] (hρ : ∀ θ, 0 ≤ ρ θ) (hρ1 : ∑ θ, ρ θ = 1) {Φ : ℕ → List (Step X A) × X → ℝ} {U : ℕ → ℕ → List (Step X A) × X → ℝ} {π : ℕ → ℕ → List (Step X A) × X → A} {κ : ℝ}
    (hκ : 1 ≤ κ) (hΦ : Top (bayes w ρ hρ hρ1) Φ) (h : ∀ k, Fits (bayes w ρ hρ hρ1) (after Φ U k) (U k) κ (π k)) (k N : ℕ) (x₀ : X) (σ : List (Step X A) → X → A) :
    paid w ρ σ x₀ N ≤ paid w ρ (fun R x => π k (N - R.length - 1) (R, x)) x₀ N + (κ - 1) * ((1 - 1 / κ) ^ k * (Φ N ([], x₀) - best (bayes w ρ hρ hρ1) N ([], x₀))) := by
  rw [paid_eq hρ hρ1 x₀ (σ := fun _ h => σ h.1 h.2) fun _ _ _ _ => rfl, paid_eq hρ hρ1 x₀ (σ := π k) fun n R x hn => by rw [show N - R.length - 1 = n by omega]]
  have h1 := (ladder hκ hΦ h k N ([], x₀)).2.2
  have h2 := earn_le (best_top (L := bayes w ρ hρ hρ1)) (fun _ h => σ h.1 h.2) N ([], x₀)
  linarith

end Bayes

end Ladder
end Bamdp

#print axioms Bamdp.Ladder.ladder
#print axioms Bamdp.Ladder.fits_of
#print axioms Bamdp.Ladder.best_met
#print axioms Bamdp.Ladder.ladder_bayes
