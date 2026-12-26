import BamdpSlowActs
import BamdpWorld

/-!
# One vector for the acts at all places

`SlowActs` keeps a number for each act at each place. Here the record is the place, the memory `(P, m)`, and ONE vector `Θ`. At every act the memory is written and `Θ` moves by what the critic says of the way in force; the weights are `exp (η ψ · Θ)` at every place, met or not. It is the same agent, stored otherwise (`same_next`, `same_earn`).

* **With an exact critic the step costs nothing** (`rise`). If the ways in force come to ONE place in common, in `T` acts at most from anywhere (`Comes`), then what a way is bettered by at any place shows in the lead of that place or in the mean (`rises`), and that telescopes. A reader of `SlowActs` found this too, as `swift` and `one_state_swift` (`review/untilwrong/UntilWrongSlow.lean`), and that the table then loses `log |A| / η + R (4 + 10 T)` beside its doubt. Here the range is asked at met records only, as the hope below isn't cut; `7 R T` once is left.
* **Which mistakes of the critic count** (`rise`, `erring`; kin to the reader's `swift_met`, `swift_off`). In full, only what it tells too little of the OTHER's acts, at places the other meets, beside the way in force: for a vector that is `astray`, the mistake `e` read along `Σ π ψ - ψ(g,a)`, with its sign. Anywhere else a mistake up to `δ` costs `2 T min(2, η κ / 2) δ` an act, `κ` what the told worths spread by: that is what a small step buys. With `η = 1 / (T κ)` it is `δ`, for `T κ log |A|` once.
* **The doubt squared** (`square`, `squared`): the hope is `φ · m + E / (2 s) φ · P φ`, linear in `φ` and `φ ⊗ φ`. It isn't cut. Its range is `R = 2 D √B + E B / (2 s)`, `D = S + √(E + (Y + ζ)² / v)`; for the best `s`, about `√(d log N / N)`, that grows as `√N`. It is counted: `9 R T + 2 R` once, and the hope moves by `E B / (2 s)` for each nat. All that is of the order `√N`. By `SlowActs.slow`, where the range counts at every act, it would be `N ^ (3/4)` (by hand). Only the mean is held in, by one test on the vector `m` (`tame`), which fails by a chance `1 / N`.
* **`one_vector`**: with `J = d log (1 + N B / (d v))` and `κ = R (1 + T + 2 ε T)`, loss at most
  `E (v + B) J / s + N s + 2 N ζ + 2 T (√B (Y + ζ) √(N J / v) + (√E √B + E B / (2 s)) J) + 2 (1 + T min(2, η κ / 2)) N ε R T + log |A| / η + 9 R T + 2 R`.
  `erring`: the same when the vector is moved by something else than the exact lead, off by any vector.
* **What is asked of the moves** (`Carries`): where an act leads is read, for any value `f` of places, by keys `χ` and one vector `Λ f`, up to a number at each place and `ε` times what `f` spreads by. What a place does whatever the act is free. The theorem only uses it for the leads of the ways in force. The error costs `2 ε R T` an act and more by the step, `R` the wide range.
* **Places without number** (`ride`, `on_a_ride`): `G` any set, `τ` any drift on it, say the circle and a turn, which never meets a place twice (`never_twice`). An act rides on by a chance, or stops, and at which stop is up to the place and the act by the keys `χ`. Then `ε = 0`, `T = 1 / p` for every way, `p` the least chance of one stop, and nothing is left to ask of the ways.
* **When a critic right at own keys is right at the rest** (`near_own`, `astray_near`, `hidden`): at a key that is a mix `Σ cᵢ xᵢ` of own ones and a rest `r`, it is wrong by `Σ |cᵢ| εᵢ + |r| |e|` at most, `e` what the vector has wrong; so own keys need to span the other's, act beside mean act, and not all. For a rest across all own keys there is an `e` of any size that no own key shows and that is `|r| |e|` there. `unmet_vector`: so sharing alone doesn't help. With a key for each act at each place it is `SlowActs.unmet` again: far keys met `1 + 4 / η` times at most, loss `N / 4 - 1`.
What it does not say.
* The critic is told the lead of the way in force, under the hope, at all places: moves known, solved anew at every act. That work isn't counted, and on endless places nothing is said on how to do it. How a critic is learned isn't looked at.
* `Carries` is a strong demand. Sure linear moves in a box, with acts that push, don't meet it in general: a way `exp (ψ · Θ)` makes leads that no fixed keys read (by hand). On a ride acts choose stops and pay, not the drift.
* `Comes` is assumed of the ways the agent comes to have, but on a ride. It is more than `SlowActs.Settles`: the place is common to all. Whether the step is free without that isn't known here.
* `R` in the error's price grows as `√N`. `T = 10`, `10⁵`, `10⁶`, `10⁷`: `ε = 10⁻³` gives 0.46, 0.26, 0.18 at the best step (`6 · 10⁻⁴` to `6 · 10⁻⁵`, so then the step is told `N`) and nothing at `η = 1`; `ε = 10⁻⁴` 0.37, 0.16, 0.08, and at `η = 1` 0.50, 0.33, 0.27; `ε = 10⁻²` 1.05, 0.84, 0.76.
* That `astray` is small isn't shown of any learned critic: it is where the learning of a critic would have to come in. Which keys the other meets isn't known to the agent.
* `S B ζ Y N` are told, for `E`, `D` and `s`. Pay linear in the keys up to `ζ`. Losses in the mean; it draws its acts.
* That the memory is `d²` numbers, and `Θ` as many again, is of the doubt. `d + |j|` would do for the rest.
* **Sizes**, over `R N` with `R = 2` the range of the PAY, best `v` and `s`, `S = B = 1`, `ζ = ε = 0`, `d = 10`, `|A| = 10`, `η = 1`. Numbers kept: `2 d² + 2 d + |j| = 220 + |j|`, for any number of places; the tables keep `d² + d` and `|A|` for each place.

  | | `10⁴` | `10⁵` | `10⁶` | `10⁷` |
  |---|---|---|---|---|
  | `one_vector`, `T = 10` | 0.76 | 0.35 | 0.14 | 0.05 |
  | table, cut hope, `T = 10` | 0.85 | 0.38 | 0.16 | 0.06 |
  | `SlowActs.one_state`, `T = 10` | 1.4 | 0.56 | 0.21 | 0.08 |
  | `HeldPlan.chancy_near`, `τ = 10` of the body | 1.1 | 0.49 | 0.20 | 0.08 |
  | `one_vector`, `T = 30` | 0.94 | 0.42 | 0.17 | 0.07 |
  | `one_vector`, `T = 10`, `Y = 0.1` | 0.42 | 0.15 | 0.05 | 0.02 |
  | table, cut hope, `T = 10`, `Y = 0.1` | 0.34 | 0.10 | 0.03 | 0.01 |

  The table's rows are by the like sum for `SlowActs.life` with this telescope; the reader's constants differ a little. Upper bounds; they don't rank the agents.

Not new in kind. Weights by the sum of all critics so far, with a linear critic: Politex (Abbasi-Yadkori et al. 2019; `T ^ (3/4)` and an error term, seen in a summary only). That natural policy gradient needs no small step when the pay is fixed: Agarwal, Kakade, Lee, Mahajan 2019, from memory. `√K` for linear moves that are unknown, in episodes, after a warm-up: Sherman et al. 2023, seen in a summary only. Moves that keys carry are linear MDPs, but for the free number at each place.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace OneVector
open LossyMemory hiding worth told
open Ladder Account HeldPlan SlowActs

variable {G A X O M : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X}

/-! ### Ways that get better at every place -/


section Rise
variable {π π' u u' : G → A → ℝ} {T lo R s κ : ℝ} {z : G}

/-- The way comes to `z` from any place in `T` acts at most, in the mean. As `SlowActs.Home`, but with the place named, so that ways can have it in common. -/
def Comes (Q : Map G A X) (π : G → A → ℝ) (z : G) (T : ℝ) : Prop := ∃ t : G → ℝ, (∀ g, 0 ≤ t g ∧ t g ≤ T) ∧ ∀ g, 1 + push Q π (off z t) g ≤ t g

lemma Comes.settles (hπ : IsWay π) (h : Comes Q π z T) : Settles Q π T := Home.settles hπ ⟨z, h⟩

/-- What the way earns an act, in the long run. -/
noncomputable def mean (Q : Map G A X) (z : G) (π u : G → A → ℝ) : ℝ := ∑ a, π z a * worth Q z π u z a

lemma worth_sum (g : G) : ∑ a, π' g a * worth Q z π u g a = ∑ a, π' g a * u g a + push Q π' (lead Q z π u) g := by
  simp only [push, ← sum_add_distrib, worth]; exact sum_congr rfl fun a _ => by ring

/-- The lead is naught at home and within `R T`; it and the mean are what the worths come to, at each place. -/
lemma mean_spec (hπ : IsWay π) (hC : Comes Q π z T) (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R) :
    lead Q z π u z = 0 ∧ (∀ g, |lead Q z π u g| ≤ R * T) ∧ (∀ g, ∑ a, π g a * worth Q z π u g a = lead Q z π u g + mean Q z π u) ∧ lo ≤ mean Q z π u ∧ mean Q z π u ≤ lo + R := by
  obtain ⟨⟨M, a1⟩, a2, ⟨c, a3⟩, a4⟩ := lead_spec (g₀ := z) hπ (hC.settles hπ) h1 h2
  obtain ⟨t, ht, hs⟩ := hC
  have e : ∀ g, ∑ a, π g a * worth Q z π u g a = lead Q z π u g + c := fun g => by rw [worth_sum, a3]
  have ec : mean Q z π u = c := by rw [mean, e, a2, zero_add]
  set f := lead Q z π u with hf
  have of : off z f = f := off_self a2
  have mm := fun g => mean_mem hπ h1 h2 g
  refine ⟨a2, fun g => abs_le.2 ⟨by linarith [a4 z g], by linarith [a4 g z]⟩, fun g => by rw [e, ec], ?_, ?_⟩ <;> rw [ec] <;> by_contra hc <;> push Not at hc
  · have h2 : ∀ g, -1 * f g ≤ 0 := quiet hπ ht hs (M := M) (fun g => by linarith [(abs_le.1 (a1 g)).1]) fun g => by rw [off_mul, of, push_mul]; linarith [a3 g, (mm g).1]
    have h3 := push_mono (Q := Q) hπ h2 z
    rw [push_mul, push_const hπ] at h3
    linarith [a3 z, (mm z).1]
  · have h2 : ∀ g, f g ≤ 0 := quiet hπ ht hs (M := M) (fun g => (abs_le.1 (a1 g)).2) fun g => by rw [of]; linarith [a3 g, (mm g).2]
    have h3 := push_mono (Q := Q) hπ h2 z
    rw [push_const hπ] at h3
    linarith [a3 z, (mm z).2]

/-- **What a way is bettered by at any place shows in the lead of that place, or in the mean.** `π'` is better than `π` by the worths of `π`, but for `κ`; the pay moved by `s`. So the betterments, added up along a life, telescope. -/
lemma rises (hπ : IsWay π) (hπ' : IsWay π') (hC : Comes Q π z T) (hC' : Comes Q π' z T) (h1 : ∀ g a, lo ≤ u g a) (h2 : ∀ g a, u g a ≤ lo + R) (h1' : ∀ g a, lo ≤ u' g a) (h2' : ∀ g a, u' g a ≤ lo + R)
    (hs : ∀ g a, |u' g a - u g a| ≤ s) (hI : ∀ g, -κ ≤ ∑ a, π' g a * worth Q z π u g a - ∑ a, π g a * worth Q z π u g a) (g : G) :
    ∑ a, π' g a * worth Q z π u g a - ∑ a, π g a * worth Q z π u g a + κ ≤ lead Q z π' u' g - lead Q z π u g + (mean Q z π' u' - mean Q z π u + s + κ) * T := by
  obtain ⟨a2, a1, a3, -, -⟩ := mean_spec hπ hC h1 h2
  obtain ⟨b2, b1, b3, -, -⟩ := mean_spec hπ' hC' h1' h2'
  obtain ⟨t, ht, ho⟩ := hC'
  set f := lead Q z π u with hf
  set f' := lead Q z π' u' with hf'
  set D := mean Q z π' u' - mean Q z π u + s + κ with hD
  set I : G → ℝ := fun g => ∑ a, π' g a * worth Q z π u g a - ∑ a, π g a * worth Q z π u g a with hId
  set d : G → ℝ := fun g => f g + -1 * f' g with hd
  have dz : d z = 0 := by simp only [hd, a2, b2]; ring
  have od : off z d = d := off_self dz
  have dM : ∀ g, d g ≤ 2 * (R * T) := fun g => by simp only [hd]; linarith [(abs_le.1 (a1 g)).2, (abs_le.1 (b1 g)).1]
  have w : ∀ g, ∑ a, π' g a * u g a - s ≤ ∑ a, π' g a * u' g a := fun g => by
    have := sum_le_sum fun a (_ : a ∈ univ) => mul_le_mul_of_nonneg_left (show u g a - s ≤ u' g a by linarith [(abs_le.1 (hs g a)).1]) (hπ'.nn g a)
    simp only [mul_sub, sum_sub_distrib] at this
    rwa [← sum_mul, hπ'.one, one_mul] at this
  have one : ∀ g, d g ≤ D - (I g + κ) + push Q π' d g := fun g => by
    have c1 := a3 g; have c2 := b3 g
    rw [worth_sum] at c2
    have c3 : I g = ∑ a, π' g a * u g a + push Q π' f g - ∑ a, π g a * worth Q z π u g a := by simp only [hId]; rw [worth_sum]
    rw [c1] at c3
    rw [hd, push_add, push_mul]
    linarith [w g]
  have D0 : 0 ≤ D := by
    by_contra hc; push Not at hc
    have h2 : ∀ g, d g ≤ 0 := quiet hπ' ht ho dM fun g => by rw [od]; linarith [one g, hI g]
    have h3 := push_mono (Q := Q) hπ' h2 z
    rw [push_const hπ'] at h3
    linarith [one z, hI z]
  have up : ∀ g, d g ≤ D * t g := fun g => by
    have := quiet hπ' ht ho (w := fun g => d g + -D * t g) (M := 2 * (R * T)) (fun g => by linarith [dM g, mul_nonneg D0 (ht g).1]) (fun g => by
      rw [off_add, od, off_mul, push_add, push_mul]
      linarith [one g, hI g, mul_le_mul_of_nonneg_left (ho g) D0]) g
    linarith
  have last : push Q π' d g ≤ D * push Q π' (off z t) g := by
    rw [← push_mul, ← off_mul]; nth_rw 1 [← od]
    exact push_mono hπ' (off_mono up) g
  have := one g
  have e1 := mul_le_mul_of_nonneg_left (ho g) D0
  have e2 := mul_le_mul_of_nonneg_left (ht g).2 D0
  change I g + κ ≤ _
  have e3 : d g = f g + -1 * f' g := rfl
  linarith

/-- The crest rises by no more than what was told is worth to the NEW weights, whatever the step. -/
lemma crest_rise {η : ℝ} (hη : 0 < η) (x q : A → ℝ) : crest η (fun a => x a + q a) ≤ crest η x + ∑ a, soft η (fun a => x a + q a) a * q a := by
  set S := ∑ b, Real.exp (η * x b) with hS
  set S' := ∑ b, Real.exp (η * (x b + q b)) with hS'
  set m := ∑ a, soft η (fun a => x a + q a) a * q a with hm
  have S0 : 0 < S := soft_mass x
  have S0' : 0 < S' := soft_mass fun a => x a + q a
  have h1 : 1 ≤ ∑ a, soft η (fun a => x a + q a) a * Real.exp (η * (m - q a)) := by
    calc (1 : ℝ) = ∑ a, soft η (fun a => x a + q a) a * (η * (m - q a) + 1) := by
          simp only [mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, mul_one, soft_one, mul_left_comm _ η, ← mul_sum, ← sum_mul, one_mul]; rw [← hm]; ring
      _ ≤ _ := sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) (soft_pos _ _).le
  have h2 : ∑ a, soft η (fun a => x a + q a) a * Real.exp (η * (m - q a)) = Real.exp (η * m) * S / S' := by
    rw [hS, mul_sum, sum_div]
    refine sum_congr rfl fun a _ => ?_
    rw [soft, div_mul_eq_mul_div, ← Real.exp_add, ← Real.exp_add]; congr 2; ring
  rw [h2, le_div_iff₀ S0', one_mul] at h1
  have h3 := Real.log_le_log S0' h1
  rw [Real.log_mul (Real.exp_pos _).ne' S0.ne', Real.log_exp] at h3
  have h4 := div_le_div_of_nonneg_right h3 hη.le
  rw [add_div, mul_div_cancel_left₀ _ hη.ne'] at h4
  change Real.log S' / η ≤ Real.log S / η + m
  linarith
end Rise

section Slow
variable {W : World Q O} {I : Mind G A M} {tell : Critic G A} {η T lo R κ : ℝ} {N : ℕ} {g₀ z : G} {μ₀ : M} {ex low stir δ : ℕ → Rec G A M → ℝ}

/-- A turn by what was told: how far its gain, as told, is from its true gain; and how much for the worse it can be. `min 2 (η κ / 2)` times the error, for a small step or a large. -/
lemma turned {p tl q : A → ℝ} {η κ δ b : ℝ} (hp : ∀ a, 0 ≤ p a) (h1 : ∑ a, p a = 1) (hη : 0 ≤ η) (hκ : ∀ a a', tl a - tl a' ≤ κ) (hδ : ∀ a, |tl a - q a - b| ≤ δ) :
    (∑ a, tilt p tl η a * tl a - ∑ a, p a * tl a) - (∑ a, tilt p tl η a * q a - ∑ a, p a * q a) ≤ min 2 (η * κ / 2) * δ ∧ -(min 2 (η * κ / 2) * δ) ≤ ∑ a, tilt p tl η a * q a - ∑ a, p a * q a := by
  have δ0 : 0 ≤ δ := (abs_nonneg _).trans (hδ (Classical.arbitrary A))
  have t1 := turn (f := fun a => tl a - q a - b) (q := tl) (r := 2 * δ) hp h1 (fun a a' => by linarith [(abs_le.1 (hδ a)).2, (abs_le.1 (hδ a')).1]) hκ hη
  have m : ∀ p : A → ℝ, (∀ a, 0 ≤ p a) → ∑ a, p a = 1 → |∑ a, p a * (tl a - q a - b)| ≤ δ := fun p hp h1 => by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    rw [← one_mul δ, ← h1, sum_mul]
    exact sum_le_sum fun a _ => by rw [abs_mul, abs_of_nonneg (hp a)]; exact mul_le_mul_of_nonneg_left (hδ a) (hp a)
  have m1 := m p hp h1
  have m2 := m _ (tilt_nn hp η) (tilt_one (q := tl) hp h1 η)
  have t2 : |∑ a, tilt p tl η a * (tl a - q a - b) - ∑ a, p a * (tl a - q a - b)| ≤ min 2 (η * κ / 2) * δ := by
    rw [min_mul_of_nonneg _ _ δ0]
    exact le_min ((abs_sub _ _).trans (by linarith)) (t1.trans (le_of_eq (by ring)))
  have e : ∀ p : A → ℝ, ∑ a, p a = 1 → ∑ a, p a * (tl a - q a - b) = ∑ a, p a * tl a - ∑ a, p a * q a - b := fun p h1 => by
    simp only [mul_sub, sum_sub_distrib]; rw [← sum_mul, h1, one_mul]
  rw [e _ (tilt_one hp h1 η), e p h1] at t2
  have t3 := turn_up (q := tl) hp h1 hη
  constructor <;> linarith [(abs_le.1 t2).1, (abs_le.1 t2).2]

/-- **The loss along a life, for a critic that errs.** All ways in force come to ONE place `z`. `under`: what the critic tells too little of an act, beside the way in force; it counts at the OTHER's acts. `δ`: how wrong it is anywhere; that counts as a turn does, `min 2 (η κ / 2)`, so by a small step it can be made small. The step has no other price than `log |A| / η`, and the range `R` comes in once and not at each act. With an exact critic this is `swift` of the reader (`review/untilwrong/UntilWrongSlow.lean`), but that the range is asked at the records met only, as a hope that isn't cut needs. -/
theorem rise (hη : 0 < η) (hN : 0 < N) (hT0 : 0 ≤ T)
    (hC : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) n h → Comes Q (force η h.2.2) z T)
    (hlo : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) n h → ∀ g a, lo ≤ I.hope h.2.1 g a) (hhi : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) n h → ∀ g a, I.hope h.2.1 g a ≤ lo + R)
    (hκ : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a a', tell (force η h.2.2) (I.hope h.2.1) g a - tell (force η h.2.2) (I.hope h.2.1) g a' ≤ κ)
    (hδ : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g, ∃ b, ∀ a, |tell (force η h.2.2) (I.hope h.2.1) g a - worth Q z (force η h.2.2) (I.hope h.2.1) g a - b| ≤ δ n h)
    {under : ℕ → Rec G A M → G → A → ℝ} (hunder : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a, (worth Q z (force η h.2.2) (I.hope h.2.1) g a - ∑ a, force η h.2.2 g a * worth Q z (force η h.2.2) (I.hope h.2.1) g a) - (tell (force η h.2.2) (I.hope h.2.1) g a - ∑ a, force η h.2.2 g a * tell (force η h.2.2) (I.hope h.2.1) g a) ≤ under n h g a)
    (hlow : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ g a, W.r g a ≤ I.hope h.2.1 g a + low n h)
    (hex : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∑ a, force η h.2.2 h.1 a * (I.hope h.2.1 h.1 a - W.r h.1 a) ≤ ex n h)
    {s : ℕ → Rec G A M → A → ℝ} (hs : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∀ a o, 0 < W.p h.1 a o → ∀ g a', |I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' - I.hope h.2.1 g a'| ≤ s n h a)
    (hstir : ∀ n h, Some (life W I tell η) N (g₀, μ₀, 0) (n + 1) h → ∑ a, force η h.2.2 h.1 a * s n h a ≤ stir n h)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (life W I tell η) (fun _ _ => ()) N (g₀, μ₀, 0) ≤
      toll (life W I tell η) (fun _ _ => ()) (fun n h => ex n h + low n h + 2 * T * stir n h + (sums L b σ N x₀ (under n h) / N + 2 * T * (min 2 (η * κ / 2) * δ n h))) N (g₀, μ₀, 0) + Real.log (Fintype.card A) / η + 7 * (R * T) := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  set l := life W I tell η with hl
  set cost := fun n h => ex n h + low n h + 2 * T * stir n h + (sums L b σ N x₀ (under n h) / N + 2 * T * (min 2 (η * κ / 2) * δ n h)) with hcost
  set K := earn L σ N x₀ / N with hK
  have spec : ∀ {n h}, Some l N (g₀, μ₀, 0) n h → _ := fun {n h} hh => mean_spec (Q := Q) (force_way η h.2.2) (hC n h hh) (hlo n h hh) (hhi n h hh)
  -- over the other's life: how far below the crest its acts are, the lead, the mean
  set Γ : Rec G A M → G → A → ℝ := fun h g a => (h.2.2 g a + -1 * crest η (h.2.2 g)) + (lead Q z (force η h.2.2) (I.hope h.2.1) g + T * mean Q z (force η h.2.2) (I.hope h.2.1)) with hΓ
  set Ψ : Rec G A M → ℝ := fun h => sums L b σ N x₀ (Γ h) / N + lead Q z (force η h.2.2) (I.hope h.2.1) h.1 + T * mean Q z (force η h.2.2) (I.hope h.2.1) with hΨ
  have avg : ∀ F F' : G → A → ℝ, (∀ g a, F g a ≤ F' g a) → sums L b σ N x₀ F / N ≤ sums L b σ N x₀ F' / N := fun F F' h => div_le_div_of_nonneg_right (sums_mono h) hN'.le
  have cst : ∀ c : ℝ, sums L b σ N x₀ (fun _ _ => c) / N = c := fun c => by rw [sums_const, mul_div_cancel_left₀ _ hN'.ne']
  set Z := 2 * (R * T) + 2 * T * (lo + R) with hZ
  have top : ∀ n h, Some l N (g₀, μ₀, 0) n h → Ψ h ≤ Z := fun n h hh => by
    obtain ⟨-, a1, -, -, a4⟩ := spec hh
    have h1 := avg (Γ h) (fun _ _ => R * T + T * (lo + R)) fun g a => by
      have := le_crest hη (h.2.2 g) a
      have := (abs_le.1 (a1 g)).2
      have := mul_le_mul_of_nonneg_left a4 hT0
      simp only [hΓ]; linarith
    rw [cst] at h1
    have := (abs_le.1 (a1 h.1)).2
    have := mul_le_mul_of_nonneg_left a4 hT0
    simp only [hΨ]; linarith
  have key : ∀ n h, Some l N (g₀, μ₀, 0) n h → n * K - earn l (fun _ _ => ()) n h ≤ Z - Ψ h + toll l (fun _ _ => ()) cost n h + n * (R * T / N) := by
    intro n
    induction n with
    | zero => intro h hh; simp only [earn, toll]; push_cast; linarith [top 0 h hh]
    | succ n ih =>
      intro h hh
      obtain ⟨a2, a1, mn, -, -⟩ := spec hh
      set π := force η h.2.2 with hπd
      set u := I.hope h.2.1 with hu
      set q := worth Q z π u with hq
      set tl := tell π u with htl
      have hπ : IsWay π := force_way η h.2.2
      set f := lead Q z π u with hf
      set ρ := mean Q z π u with hρ
      choose bb hb using hδ n h hh
      have δ0 : 0 ≤ δ n h := (abs_nonneg _).trans (hb g₀ (Classical.arbitrary A))
      set e := min 2 (η * κ / 2) * δ n h with he
      set U := sums L b σ N x₀ (under n h) / N with hU
      have h1 : ∀ g a, W.r g a ≤ (ρ + low n h) + ((q g a + -1 * (f g + ρ)) + (f g + -1 * ahead Q f g a)) := fun g a => by
        have b1 := hlow n h hh g a
        have b4 : q g a = u g a + ahead Q f g a := rfl
        linarith
      set E := sums L b σ N x₀ (fun g a => q g a + -1 * (f g + ρ)) / N with hE
      have h2 : K ≤ ρ + low n h + E + R * T / N := by
        have h3 := sums_mono (L := L) (b := b) (σ := σ) (N := N) (x := x₀) h1
        rw [sums_pay C, sums_add, sums_const, sums_add] at h3
        have h4 := sums_lead C (f := f) (l := f (b x₀) - R * T) (σ := σ) (fun g => by
          have := (hC _ h hh).settles hπ
          have := lead_spec (g₀ := z) hπ this (hlo _ h hh) (hhi _ h hh)
          linarith [this.2.2.2 (b x₀) g]) N x₀
        have h5 : earn L σ N x₀ ≤ N * (ρ + low n h) + (sums L b σ N x₀ (fun g a => q g a + -1 * (f g + ρ)) + R * T) := by linarith
        have h6 := div_le_div_of_nonneg_right h5 hN'.le
        rw [add_div, add_div, mul_div_cancel_left₀ _ hN'.ne'] at h6; linarith
      set θ' : G → A → ℝ := fun g a => h.2.2 g a + tl g a with hθ
      -- the record after an act
      have h5 : ∀ a o, 0 < W.p h.1 a o → sums L b σ N x₀ (Γ h) / N + E + f (W.come h.1 a o) + T * ρ - U - 2 * T * (s n h a + e) ≤ Ψ (l.next h () (a, o)) := fun a o ho => by
        have hs' := hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) ho)
        set h' := l.next h () (a, o) with hh'
        have e1 : h'.2.2 = θ' := next_told h a o
        have e2 : h'.1 = W.come h.1 a o := next_place h a o
        have e3 : h'.2.1 = I.write h.2.1 h.1 a (W.pay h.1 a o) := next_mem h a o
        set π' := force η h'.2.2 with hπ'
        have et : ∀ g a, π' g a = tilt (π g) (tl g) η a := fun g a => by rw [hπ', e1]; exact soft_tilt (h.2.2 g) (tl g) a
        have wπ' : IsWay π' := force_way η h'.2.2
        have tu := fun g => turned (hπ.nn g) (hπ.one g) hη.le (hκ n h hh g) (hb g)
        have err' : ∀ g, (∑ a, π' g a * tl g a - ∑ a, π g a * tl g a) - (∑ a, π' g a * q g a - ∑ a, π g a * q g a) ≤ e := fun g => by
          simp only [et]; exact (tu g).1
        have better : ∀ g, -e ≤ ∑ a, π' g a * q g a - ∑ a, π g a * q g a := fun g => by simp only [et]; exact (tu g).2
        have r := rises (s := s n h a) (κ := e) hπ wπ' (hC _ h hh) (hC _ h' hs') (hlo _ h hh) (hhi _ h hh) (hlo _ h' hs') (hhi _ h' hs') (by rw [e3]; exact hs n h hh a o ho) better
        have g1 : ∀ g a', Γ h g a' + (q g a' + -1 * (f g + ρ)) + (-1 * under n h g a' + -(T * (s n h a + e))) ≤ Γ h' g a' := fun g a' => by
          have c1 := crest_rise hη (h.2.2 g) (tl g)
          have c2 : ∑ a, soft η (fun a => h.2.2 g a + tl g a) a * tl g a = ∑ a, π' g a * tl g a := by rw [hπ', e1]; rfl
          rw [c2] at c1
          have c3 := hunder n h hh g a'
          have c4 := err' g
          have c5 := r g
          have c6 := mn g
          simp only [hΓ]; rw [e1]; change _ ≤ (h.2.2 g a' + tl g a' + -1 * crest η (fun a => h.2.2 g a + tl g a)) + _
          rw [← e1]
          change _ + _ + _ ≤ _ + (lead Q z π' (I.hope h'.2.1) g + T * mean Q z π' (I.hope h'.2.1))
          linarith
        have g2 := avg _ _ g1
        rw [sums_add (fun g a' => Γ h g a' + (q g a' + -1 * (f g + ρ))), sums_add (Γ h), sums_add (fun g a' => -1 * under n h g a'), sums_mul (-1) (under n h), add_div, add_div, add_div, cst, mul_div_assoc] at g2
        have g3 := r h'.1
        have g4 := better h'.1
        rw [e2] at g3 g4
        simp only [hΨ]; rw [e2]
        change _ ≤ _ + lead Q z π' (I.hope h'.2.1) _ + T * mean Q z π' (I.hope h'.2.1)
        linarith
      have h6 : ∑ a, π h.1 a * ∑ o, W.p h.1 a o * f (W.come h.1 a o) = push Q π f h.1 := by
        simp only [W.moves]; rfl
      have h7 : ∑ y, l.p h () y * ((n * K - earn l (fun _ _ => ()) n (l.next h () y)) - toll l (fun _ _ => ()) cost n (l.next h () y)) ≤
          ∑ a, π h.1 a * ∑ o, W.p h.1 a o * ((Z + n * (R * T / N) - (sums L b σ N x₀ (Γ h) / N + E + T * ρ) + (U + 2 * T * e) + 2 * T * s n h a) + -1 * f (W.come h.1 a o)) := by
        rw [Fintype.sum_prod_type]
        refine sum_le_sum fun a _ => ?_
        rw [mul_sum]
        refine sum_le_sum fun o _ => ?_
        change π h.1 a * W.p h.1 a o * _ ≤ _
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (hπ.nn _ _)
        rcases (W.nn h.1 a o).eq_or_lt with ho | ho
        · rw [← ho, zero_mul, zero_mul]
        · refine mul_le_mul_of_nonneg_left ?_ ho.le
          have b1 := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) ho))
          have b2 := h5 a o ho
          linarith
      have h8 : ∑ a, π h.1 a * ∑ o, W.p h.1 a o * ((Z + n * (R * T / N) - (sums L b σ N x₀ (Γ h) / N + E + T * ρ) + (U + 2 * T * e) + 2 * T * s n h a) + -1 * f (W.come h.1 a o)) =
          Z + n * (R * T / N) - (sums L b σ N x₀ (Γ h) / N + E + T * ρ) + (U + 2 * T * e) + 2 * T * ∑ a, π h.1 a * s n h a - push Q π f h.1 := by
        rw [← h6]
        simp only [mul_add, sum_add_distrib, ← sum_mul, W.one, hπ.one, one_mul, mul_left_comm _ (-1 : ℝ), ← mul_sum]
        have : ∑ a, π h.1 a * (2 * T * s n h a) = 2 * T * ∑ a, π h.1 a * s n h a := by rw [mul_sum]; exact sum_congr rfl fun a _ => by ring
        rw [this]; ring
      have e1 : earn l (fun _ _ => ()) (n + 1) h = ∑ a, π h.1 a * W.r h.1 a + ∑ y, l.p h () y * earn l (fun _ _ => ()) n (l.next h () y) := by
        simp only [earn, mul_add, sum_add_distrib]; congr 1
        rw [Fintype.sum_prod_type]
        refine sum_congr rfl fun a _ => ?_
        rw [World.r, mul_sum]; exact sum_congr rfl fun o _ => mul_assoc _ _ _
      have e2 : ∑ y, l.p h () y * ((n * K - earn l (fun _ _ => ()) n (l.next h () y)) - toll l (fun _ _ => ()) cost n (l.next h () y)) = n * K - ∑ y, l.p h () y * earn l (fun _ _ => ()) n (l.next h () y) - ∑ y, l.p h () y * toll l (fun _ _ => ()) cost n (l.next h () y) := by
        simp only [mul_sub, sum_sub_distrib]; rw [← sum_mul, l.one, one_mul]
      have h9 := hex n h hh
      have h10 : ∑ a, π h.1 a * (u h.1 a - W.r h.1 a) = f h.1 + ρ - push Q π f h.1 - ∑ a, π h.1 a * W.r h.1 a := by
        have := mn h.1; rw [worth_sum] at this
        simp only [mul_sub, sum_sub_distrib]; linarith
      have h11 := mul_le_mul_of_nonneg_left (hstir n h hh) (by linarith : 0 ≤ 2 * T)
      rw [h10] at h9
      rw [e2, h8] at h7
      have e3 : toll l (fun _ _ => ()) cost (n + 1) h = cost n h + ∑ y, l.p h () y * toll l (fun _ _ => ()) cost n (l.next h () y) := rfl
      have e4 : cost n h = ex n h + low n h + 2 * T * stir n h + (U + 2 * T * e) := rfl
      have e5 : Ψ h = sums L b σ N x₀ (Γ h) / N + f h.1 + T * ρ := rfl
      rw [e1, e3, e4, e5]; push_cast; linarith
  have h1 := key N _ .start
  obtain ⟨-, a1, -, a3, -⟩ := spec .start
  have h2 := avg (fun _ _ => -(Real.log (Fintype.card A) / η) + (-(R * T) + T * lo)) (Γ (g₀, μ₀, 0)) fun g a => by
    have e : crest η ((0 : G → A → ℝ) g) = Real.log (Fintype.card A) / η := crest_zero
    have := (abs_le.1 (a1 g)).1
    have := mul_le_mul_of_nonneg_left a3 hT0
    simp only [hΓ]; rw [e, Pi.zero_apply, Pi.zero_apply]; linarith
  rw [cst] at h2
  have h3 := (abs_le.1 (a1 g₀)).1
  have h4 := mul_le_mul_of_nonneg_left a3 hT0
  have h5 : Ψ (g₀, μ₀, 0) = sums L b σ N x₀ (Γ (g₀, μ₀, 0)) / N + lead Q z (force η 0) (I.hope μ₀) g₀ + T * mean Q z (force η 0) (I.hope μ₀) := rfl
  have e1 : (N : ℝ) * K = earn L σ N x₀ := by rw [hK]; field_simp
  have e2 : (N : ℝ) * (R * T / N) = R * T := by field_simp
  rw [e1, e2, h5] at h1
  dsimp only at h3 h4
  linarith
end Slow

/-! ### A filter written at every act, whatever is hoped of it -/

section Filter
variable {k : Type*} [Fintype k] [DecidableEq k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B E η : ℝ} {N : ℕ} {g₀ : G} {tell : Critic G A}

/-- The filter's writes, with any hope read from it. -/
noncomputable def written (φ : G → A → k → ℝ) (v : ℝ) (hope : Matrix k k ℝ × (k → ℝ) → G → A → ℝ) : Mind G A (Matrix k k ℝ × (k → ℝ)) where
  write := (filter φ v 0 0 0 0).write
  hope := hope
  old _ _ := False

/-- What its own life tells a filter, as in `SlowActs.filtered`: the truth is out of its reach by a chance `1 / N`, in all, and the nats add up to `J`. -/
lemma own_life [Nonempty k] {hope : Matrix k k ℝ × (k → ℝ) → G → A → ℝ} (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) :
    let l := life W (written φ v hope) tell η
    let x₁ : FRec G A k := (g₀, (1, 0), 0)
    (∀ n h, Some l N x₁ n h → h.2.1.1.PosDef ∧ ∀ x, x ⬝ᵥ h.2.1.1 *ᵥ x ≤ x ⬝ᵥ x) ∧
    (∃ bad : ℕ → FRec G A k → ℝ, (∀ n h, 0 ≤ bad n h) ∧ (∀ n h, Some l N x₁ (n + 1) h → ¬Belief.energy h.2.1.1 h.2.1.2 w ≤ E → 1 ≤ bad n h) ∧ toll l (fun _ _ => ()) bad N x₁ ≤ 1) ∧
    toll l (fun _ _ => ()) (told φ v η) N x₁ ≤ nats k B v N ∧ toll l (fun _ _ => ()) (fun n h => √(told φ v η n h)) N x₁ ≤ √(N * nats k B v N) := by
  intro l x₁
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB0 N
  set J := nats k B v N with hJd
  set L' := acts W (written φ v hope) tell η with hL'
  have toL : ∀ {n h}, Some l N x₁ n h → Some L' N x₁ n h := fun hh => drawn_some hh
  -- the filter's own account, whatever act is taken
  have Mm : Memory L' (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N x₁ (fun _ h => h.2.1.1) (fun _ h => h.2.1.2) :=
    { P0 := rfl, m0 := rfl
      writeP := fun n h a o _ _ => by rw [stepP_neg]; rfl
      writem := fun n h a o _ _ => by
        rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
        change h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • _ = h.2.1.2 + (-(-W.pay h.1 a o - -(φ h.1 a ⬝ᵥ h.2.1.2))) • _
        congr 2; ring }
  have hpr : ∀ n h a, price L' (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads L' (fun _ _ => 0) (fun _ h a => -φ h.1 a) N x₁ w ζ Y S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : FRec G A k) => h.2.1.1) (fun _ h => h.2.1.2) w ζ Y S v N with hst
  set F : FRec G A k → Prop := fun h => Belief.energy h.2.1.1 h.2.1.2 w ≤ E with hF
  set bad : ℕ → FRec G A k → ℝ := fun n h => 1 / N * Real.exp (st (n + 1) h) with hbad
  have bad0 : ∀ n h, 0 ≤ bad n h := fun n h => by simp only [hbad]; positivity
  have pos : ∀ {n h}, Some l N x₁ n h → h.2.1.1.PosDef := fun hh => Mm.pos hv (toL hh)
  have bad1 : ∀ n h, Some l N x₁ (n + 1) h → ¬F h → 1 ≤ bad n h := fun n h hh hn => by
    have h1 := not_le.1 hn
    have h2 := Mm.nats_le hv hB0 Rd.key (toL hh)
    have h3 : 4 * Y ^ 2 / v * st (n + 1) h = Belief.energy h.2.1.1 h.2.1.2 w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log h.2.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - (n + 1 : ℕ)) := by
      rw [hst, stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
    have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
    have h5 : 0 ≤ 2 * ζ ^ 2 / v * (n + 1 : ℕ) := by positivity
    have h6 : E = S ^ 2 + (Y + ζ) ^ 2 / v * J + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
    have h7 : Real.log N ≤ st (n + 1) h := le_of_mul_le_mul_left (by linarith : 4 * Y ^ 2 / v * Real.log N ≤ 4 * Y ^ 2 / v * st (n + 1) h) (by positivity)
    have h8 := Real.exp_le_exp.2 h7
    rw [Real.exp_log hN'] at h8
    simp only [hbad]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
  have badsum : ∀ n h, Some l N x₁ n h → toll l (fun _ _ => ()) bad n h ≤ n * (1 / N * Real.exp (st n h)) := by
    intro n
    induction n with
    | zero => intro h _; simp [toll]
    | succ n ih =>
      intro h hh
      have h1 : ∑ z, l.p h () z * toll l (fun _ _ => ()) bad n (l.next h () z) ≤ n * (1 / N * Real.exp (st (n + 1) h)) := by
        calc _ ≤ ∑ a, force η h.2.2 h.1 a * ∑ o, W.p h.1 a o * (n * (1 / N) * Real.exp (st n (L'.next h a o))) := by
              rw [Fintype.sum_prod_type]
              refine sum_le_sum fun a _ => ?_
              rw [mul_sum]
              refine sum_le_sum fun o _ => ?_
              change force η h.2.2 h.1 a * W.p h.1 a o * _ ≤ _
              rw [mul_assoc]
              refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
              rcases (W.nn h.1 a o).eq_or_lt with e | e
              · rw [← e, zero_mul, zero_mul]
              · refine mul_le_mul_of_nonneg_left ?_ e.le
                have := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) e))
                rw [mul_assoc]; exact this
          _ ≤ ∑ a, force η h.2.2 h.1 a * (n * (1 / N) * Real.exp (st (n + 1) h)) := sum_le_sum fun a _ => by
              refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
              have h2 := stake_step Mm hv hY hζ Rd (toL hh) a
              have e : ∑ o, W.p h.1 a o * (n * (1 / N) * Real.exp (st n (L'.next h a o))) = n * (1 / N) * ∑ o, W.p h.1 a o * Real.exp (st n (L'.next h a o)) := by
                rw [mul_sum]; exact sum_congr rfl fun o _ => by ring
              rw [e]; exact mul_le_mul_of_nonneg_left h2 (by positivity)
          _ = _ := by rw [← sum_mul, (force_way η h.2.2).one, one_mul]; ring
      have e : toll l (fun _ _ => ()) bad (n + 1) h = bad n h + ∑ z, l.p h () z * toll l (fun _ _ => ()) bad n (l.next h () z) := rfl
      rw [e]; simp only [hbad] at h1 ⊢; push_cast; linarith
  have badall : toll l (fun _ _ => ()) bad N x₁ ≤ 1 := by
    refine (badsum N _ .start).trans ?_
    rw [← mul_assoc, mul_one_div_cancel hN'.ne', one_mul]
    refine Real.exp_le_one_iff.2 ?_
    simp only [hst, x₁, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS)
  -- the nats
  have nat0 : ∀ {n h}, Some l N x₁ n h → ∀ a, 0 ≤ nat φ v h a := fun hh a => Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (Gaussian.form_nonneg (pos hh) _) hv.le))
  have told0 : ∀ {n h}, Some l N x₁ n h → ∀ m, 0 ≤ told φ v η m h := fun hh m => sum_nonneg fun a _ => mul_nonneg (soft_pos _ _).le (nat0 hh a)
  have toldsum : ∀ n h, Some l N x₁ n h → toll l (fun _ _ => ()) (told φ v η) n h ≤ Gaussian.room v B n h.2.1.1 := by
    intro n
    induction n with
    | zero => intro h hh; exact Gaussian.room_nonneg hv hB0 (pos hh) 0
    | succ n ih =>
      intro h hh
      have h1 : ∑ z, l.p h () z * toll l (fun _ _ => ()) (told φ v η) n (l.next h () z) ≤ ∑ a, force η h.2.2 h.1 a * (Gaussian.room v B (n + 1) h.2.1.1 - nat φ v h a) := by
        rw [Fintype.sum_prod_type]
        refine sum_le_sum fun a _ => ?_
        have h2 := Gaussian.room_step hv (hB h.1 a) (pos hh) n
        rw [← one_mul (_ - _), ← W.one h.1 a, sum_mul, mul_sum]
        refine sum_le_sum fun o _ => ?_
        change force η h.2.2 h.1 a * W.p h.1 a o * _ ≤ _
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ (soft_pos _ _).le
        rcases (W.nn h.1 a o).eq_or_lt with e | e
        · rw [← e, zero_mul, zero_mul]
        · refine mul_le_mul_of_nonneg_left ?_ e.le
          have h3 : toll l (fun _ _ => ()) (told φ v η) n (l.next h () (a, o)) ≤ Gaussian.room v B n (Belief.stepP v (φ h.1 a) h.2.1.1) := ih _ (hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) e))
          rw [nat]; linarith
      simp only [mul_sub, sum_sub_distrib] at h1
      rw [← sum_mul, (force_way η h.2.2).one, one_mul] at h1
      have e : toll l (fun _ _ => ()) (told φ v η) (n + 1) h = told φ v η n h + ∑ z, l.p h () z * toll l (fun _ _ => ()) (told φ v η) n (l.next h () z) := rfl
      rw [e, told]; linarith
  have toldall : toll l (fun _ _ => ()) (told φ v η) N x₁ ≤ J := by
    have h1 := toldsum N _ .start
    have h2 := Mm.room_le hv Rd.key (.start (N := N))
    rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at h2
    exact h1.trans h2
  have rootall := toll_root (L := l) (π := fun _ _ => ()) (N := N) (h₀ := x₁) (g := told φ v η) (fun n h hh => told0 (some_way hh) n) toldall hJ
  exact ⟨fun n h hh => ⟨pos hh, fun x => Mm.form_le hv x (toL hh)⟩, ⟨bad, bad0, bad1, badall⟩, toldall, rootall⟩
end Filter

/-! ### The doubt, squared -/

section Square
variable {k : Type*} [Fintype k] [DecidableEq k] {φ : G → A → k → ℝ} {v ζ Y S B E s D : ℝ}

open Classical in
/-- The mean, or nothing if it is larger than the truth can make it. One vector either way. -/
noncomputable def tame (D : ℝ) (m : k → ℝ) : k → ℝ := if m ⬝ᵥ m ≤ D ^ 2 then m else 0

/-- **The hope with the doubt squared**: `φ · m + E / (2 s) φ · P φ`. Linear in `φ` and `φ ⊗ φ`; no root, no cut. By `√u ≤ u / (2 s) + s / 2` it is too low by `s / 2 + ζ` at most, the same for all acts. -/
noncomputable def square (φ : G → A → k → ℝ) (E s D : ℝ) (μ : Matrix k k ℝ × (k → ℝ)) (g : G) (a : A) : ℝ := φ g a ⬝ᵥ tame D μ.2 + E / (2 * s) * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a)

lemma dot_le {x m : k → ℝ} (hx : x ⬝ᵥ x ≤ B) (hD : 0 ≤ D) (hm : m ⬝ᵥ m ≤ D ^ 2) : |x ⬝ᵥ m| ≤ D * √B := by
  have hB : 0 ≤ B := (dot_nonneg x).trans hx
  have h := Gaussian.form_sq_le (P := (1 : Matrix k k ℝ)) .one x m
  simp only [one_mulVec] at h
  refine abs_le_of_sq_le_sq (h.trans ?_) (by positivity)
  rw [mul_pow, Real.sq_sqrt hB, mul_comm]
  exact mul_le_mul hm hx (dot_nonneg _) (sq_nonneg _)

lemma tame_le {x m : k → ℝ} (hx : x ⬝ᵥ x ≤ B) (hD : 0 ≤ D) : |x ⬝ᵥ tame D m| ≤ D * √B := by
  unfold tame; split_ifs with h
  · exact dot_le hx hD h
  · rw [dotProduct_zero, abs_zero]; positivity

/-- A mean whose reach holds the truth is no larger than `S + √E`. -/
lemma near_true {P : Matrix k k ℝ} (hP : P.PosDef) (h1 : ∀ x, x ⬝ᵥ P *ᵥ x ≤ x ⬝ᵥ x) {m w : k → ℝ} (hS0 : 0 ≤ S) (hS : w ⬝ᵥ w ≤ S ^ 2) (hE : Belief.energy P m w ≤ E) : m ⬝ᵥ m ≤ (S + √E) ^ 2 := by
  have E0 : 0 ≤ E := (OneWorld.energy_nonneg hP m w).trans hE
  have h2 := OneWorld.gap_sq_le hP m w (m - w)
  set y := (m - w) ⬝ᵥ (m - w) with hy
  have y0 : 0 ≤ y := dot_nonneg _
  have h3 : y ^ 2 ≤ y * E := by
    have e : ((m - w) ⬝ᵥ w - (m - w) ⬝ᵥ m) ^ 2 = y ^ 2 := by rw [hy, dotProduct_sub (m - w) m w]; ring
    rw [← e]; exact h2.trans (mul_le_mul (h1 _) hE (OneWorld.energy_nonneg hP m w) y0)
  have h4 : y ≤ √E ^ 2 := by
    rw [Real.sq_sqrt E0]
    rcases y0.eq_or_lt with h | h
    · rw [← h]; exact E0
    · exact le_of_mul_le_mul_left (by rw [← sq]; exact h3) h
  have h5 := (abs_le.1 (dot_le (x := w) (m := m - w) (B := S ^ 2) (D := √E) hS (Real.sqrt_nonneg _) h4)).2
  rw [Real.sqrt_sq hS0] at h5
  have e : m ⬝ᵥ m = w ⬝ᵥ w + 2 * (w ⬝ᵥ (m - w)) + y := by
    rw [hy]; simp only [dotProduct_sub, sub_dotProduct, dotProduct_comm m w]; ring
  rw [e]; linarith

/-- One write moves the mean's reading of any act by little (the first half of `SlowActs.hope_moves`). -/
lemma mean_moves {P : Matrix k k ℝ} (hP : P.PosDef) {y₀ : ℝ} (hv : 0 < v) {m w f x : k → ℝ} (hE : Belief.energy P m w ≤ E) {y : ℝ} (hy : |y - f ⬝ᵥ w| ≤ y₀) (hx : x ⬝ᵥ P *ᵥ x ≤ B) :
    |x ⬝ᵥ (m + (y - f ⬝ᵥ m) • Belief.gain v P f) - x ⬝ᵥ m| ≤ √B * y₀ * √(Real.log (1 + f ⬝ᵥ P *ᵥ f / v) / v) + √E * √B * Real.log (1 + f ⬝ᵥ P *ᵥ f / v) := by
  set z := f ⬝ᵥ P *ᵥ f with hz
  set l := Real.log (1 + z / v) with hl
  have z0 : 0 ≤ z := Gaussian.form_nonneg hP f
  have q0 : 0 ≤ x ⬝ᵥ P *ᵥ x := Gaussian.form_nonneg hP x
  have hs : 0 < v + z := by linarith
  have l1 := nat_part hv z0
  have l0 : 0 ≤ l := (div_nonneg z0 hs.le).trans l1
  have y0 : 0 ≤ y₀ := (abs_nonneg _).trans hy
  have cs : |f ⬝ᵥ P *ᵥ x| ≤ √B * √z := by
    rw [← Real.sqrt_mul (q0.trans hx)]
    refine Real.abs_le_sqrt ((Gaussian.form_sq_le hP f x).trans ?_)
    have := mul_le_mul_of_nonneg_right hx z0
    rw [← hz]; linarith
  have e1 : x ⬝ᵥ Belief.gain v P f = (f ⬝ᵥ P *ᵥ x) / (v + z) := by
    rw [Belief.gain, dotProduct_smul, smul_eq_mul, Belief.spread, inv_mul_eq_div, Gaussian.symm_form hP]
  have e2 : |y - f ⬝ᵥ m| ≤ y₀ + √E * √z := by
    have h1 := (LifeList.off_le hP m w f).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hE) (Real.sqrt_nonneg _))
    rw [show LifeList.width P f = √z from rfl] at h1
    rw [show y - f ⬝ᵥ m = (y - f ⬝ᵥ w) - f ⬝ᵥ (m - w) by rw [dotProduct_sub]; ring]
    exact (abs_sub _ _).trans (add_le_add hy h1)
  have r1 : √z / (v + z) ≤ √(l / v) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [div_pow, Real.sq_sqrt z0, sq, ← div_div]
    exact (div_le_div_of_nonneg_right l1 hs.le).trans (div_le_div_of_nonneg_left l0 hv (by linarith))
  rw [dotProduct_add, dotProduct_smul, smul_eq_mul, add_sub_cancel_left, abs_mul, e1, abs_div, abs_of_pos hs]
  calc _ ≤ (y₀ + √E * √z) * (√B * √z / (v + z)) := mul_le_mul e2 (div_le_div_of_nonneg_right cs hs.le) (by positivity) (by positivity)
    _ = √B * y₀ * (√z / (v + z)) + √E * √B * (√z * √z / (v + z)) := by ring
    _ ≤ _ := by
      rw [Real.mul_self_sqrt z0]
      exact add_le_add (mul_le_mul_of_nonneg_left r1 (by positivity)) (mul_le_mul_of_nonneg_left l1 (by positivity))

/-- And no doubt, squared, by more than `B` for each nat. -/
lemma form_moves {P : Matrix k k ℝ} (hP : P.PosDef) (hv : 0 < v) {f x : k → ℝ} (hx : x ⬝ᵥ P *ᵥ x ≤ B) :
    |x ⬝ᵥ Belief.stepP v f P *ᵥ x - x ⬝ᵥ P *ᵥ x| ≤ B * Real.log (1 + f ⬝ᵥ P *ᵥ f / v) := by
  have z0 : 0 ≤ f ⬝ᵥ P *ᵥ f := Gaussian.form_nonneg hP f
  have q0 : 0 ≤ x ⬝ᵥ P *ᵥ x := Gaussian.form_nonneg hP x
  have hs : 0 < v + f ⬝ᵥ P *ᵥ f := by linarith
  rw [step_form hP f x, sub_sub_cancel_left, abs_neg, abs_of_nonneg (by positivity)]
  calc _ ≤ (v + f ⬝ᵥ P *ᵥ f)⁻¹ * ((f ⬝ᵥ P *ᵥ f) * (x ⬝ᵥ P *ᵥ x)) := mul_le_mul_of_nonneg_left (Gaussian.form_sq_le hP f x) (by positivity)
    _ = (x ⬝ᵥ P *ᵥ x) * ((f ⬝ᵥ P *ᵥ f) / (v + f ⬝ᵥ P *ᵥ f)) := by ring
    _ ≤ _ := mul_le_mul hx (nat_part hv z0) (by positivity) (q0.trans hx)
end Square

section Loss
variable {k : Type*} [Fintype k] [DecidableEq k] {W : World Q O} {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B E s D R η T δ κ : ℝ} {N : ℕ} {g₀ z : G} {tell : Critic G A}

/-- **The loss with the doubt squared**, for any critic told that hope. `R` is the range of the hope, NOT of the pay: it is counted. `under` and `δ` are the critic's errors, as in `rise`. -/
theorem squared [Nonempty k] (hη : 0 < η) (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hs : 0 < s) (hS0 : 0 ≤ S) (hT : 0 ≤ T) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hD : D = S + √(E + (Y + ζ) ^ 2 / v)) (hR : R = 2 * D * √B + E / (2 * s) * B)
    (hC : ∀ n h, Some (life W (written φ v (square φ E s D)) tell η) N (g₀, (1, 0), 0) n h → Comes Q (force η h.2.2) z T)
    (hδ : ∀ n h, Some (life W (written φ v (square φ E s D)) tell η) N (g₀, (1, 0), 0) (n + 1) h → ∀ g, ∃ b, ∀ a, |tell (force η h.2.2) (square φ E s D h.2.1) g a - worth Q z (force η h.2.2) (square φ E s D h.2.1) g a - b| ≤ δ)
    (hκ : ∀ n h, Some (life W (written φ v (square φ E s D)) tell η) N (g₀, (1, 0), 0) (n + 1) h → ∀ g a a', tell (force η h.2.2) (square φ E s D h.2.1) g a - tell (force η h.2.2) (square φ E s D h.2.1) g a' ≤ κ)
    {under : ℕ → FRec G A k → G → A → ℝ} (hu : ∀ n h, Some (life W (written φ v (square φ E s D)) tell η) N (g₀, (1, 0), 0) (n + 1) h → ∀ g a, (worth Q z (force η h.2.2) (square φ E s D h.2.1) g a - ∑ a, force η h.2.2 g a * worth Q z (force η h.2.2) (square φ E s D h.2.1) g a) - (tell (force η h.2.2) (square φ E s D h.2.1) g a - ∑ a, force η h.2.2 g a * tell (force η h.2.2) (square φ E s D h.2.1) g a) ≤ under n h g a)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (life W (written φ v (square φ E s D)) tell η) (fun _ _ => ()) N (g₀, (1, 0), 0) ≤
      (E * (v + B) / s * nats k B v N + N * s + 2 * N * ζ) + 2 * T * (√B * (Y + ζ) * √(N * (nats k B v N / v)) + (√E * √B + E * B / (2 * s)) * nats k B v N)
      + (toll (life W (written φ v (square φ E s D)) tell η) (fun _ _ => ()) (fun n h => sums L b σ N x₀ (under n h) / N) N (g₀, (1, 0), 0) + 2 * T * (N * (min 2 (η * κ / 2) * δ))) + Real.log (Fintype.card A) / η + (9 * (R * T) + 2 * R) := by
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hE0 : 0 ≤ E := by rw [hE, reach]; positivity
  have hD0 : 0 ≤ D := by rw [hD]; positivity
  have c0 : 0 ≤ E / (2 * s) := by positivity
  have hSD : S ≤ D := by rw [hD]; linarith [Real.sqrt_nonneg (E + (Y + ζ) ^ 2 / v)]
  have hSB : S * √B ≤ D * √B := mul_le_mul_of_nonneg_right hSD (Real.sqrt_nonneg _)
  have hR0 : 0 ≤ R := by rw [hR]; positivity
  obtain ⟨pos, ⟨bad, bad0, bad1, badall⟩, toldall, rootall⟩ := own_life (g₀ := g₀) (tell := tell) (η := η) (hope := square φ E s D) hN hv hY hr' hc hS hB hE
  set I := written φ v (square φ E s D) with hI
  set l := life W I tell η with hl
  set x₁ : FRec G A k := (g₀, (1, 0), 0) with hx₁
  set J := nats k B v N with hJd
  have wide : ∀ {n h}, Some l N x₁ n h → ∀ g a, 0 ≤ φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a ∧ φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a ≤ B := fun hh g a => ⟨Gaussian.form_nonneg (pos _ _ hh).1 _, ((pos _ _ hh).2 _).trans (hB g a)⟩
  have nat0 : ∀ {n h}, Some l N x₁ n h → ∀ a, 0 ≤ nat φ v h a := fun hh a => Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (wide hh _ a).1 hv.le))
  have low : ∀ n h, Some l N x₁ n h → ∀ g a, -(D * √B) ≤ I.hope h.2.1 g a := fun n h hh g a => by
    have h1 := (abs_le.1 (tame_le (m := h.2.1.2) (hB g a) hD0)).1
    have h2 := mul_nonneg c0 (wide hh g a).1
    change _ ≤ square φ E s D h.2.1 g a; unfold square; linarith
  have high : ∀ n h, Some l N x₁ n h → ∀ g a, I.hope h.2.1 g a ≤ -(D * √B) + R := fun n h hh g a => by
    have h1 := (abs_le.1 (tame_le (m := h.2.1.2) (hB g a) hD0)).2
    have h2 := mul_le_mul_of_nonneg_left (wide hh g a).2 c0
    change square φ E s D h.2.1 g a ≤ _; unfold square; rw [hR]; linarith
  have true_le : ∀ g a, |W.r g a| ≤ S * √B + ζ := fun g a => by
    have h1 := dot_le (hB g a) hS0 hS
    calc |W.r g a| = |(W.r g a - φ g a ⬝ᵥ w) + φ g a ⬝ᵥ w| := by ring_nf
      _ ≤ _ := (abs_add_le _ _).trans (by linarith [hr' g a])
  have two : ∀ {n h}, Some l N x₁ n h → Belief.energy h.2.1.1 h.2.1.2 w ≤ E → tame D h.2.1.2 = h.2.1.2 ∧ ∀ g a, |φ g a ⬝ᵥ (h.2.1.2 - w)| ≤ E / (2 * s) * (φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a) + s / 2 := fun {n h} hh hF => by
    constructor
    · refine ite_eq_left ((near_true (pos _ _ hh).1 (pos _ _ hh).2 hS0 hS hF).trans ?_)
      rw [hD]
      exact pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity)))) 2
    · intro g a
      refine ((LifeList.off_le (pos _ _ hh).1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hF) (Real.sqrt_nonneg _))).trans ?_
      set q := φ g a ⬝ᵥ h.2.1.1 *ᵥ φ g a with hq
      change √E * √q ≤ _
      have q0 : 0 ≤ q := (wide hh g a).1
      have e : (√E * √q) ^ 2 = E * q := by rw [mul_pow, Real.sq_sqrt hE0, Real.sq_sqrt q0]
      have h1 := sq_nonneg (√E * √q - s)
      have h2 : 2 * s * (√E * √q) ≤ E * q + s ^ 2 := by linarith [sub_sq (√E * √q) s]
      rw [show E / (2 * s) * q + s / 2 = (E * q + s ^ 2) / (2 * s) by field_simp, le_div_iff₀ (by positivity)]; linarith
  have hs0 := rise (Q := Q) (W := W) (I := I) (tell := tell) (η := η) (T := T) (lo := -(D * √B)) (R := R) (N := N) (g₀ := g₀) (z := z) (μ₀ := ((1 : Matrix k k ℝ), (0 : k → ℝ)))
    (ex := fun n h => (E * (v + B) / s * told φ v η n h + (s / 2 + ζ)) + R * bad n h) (low := fun n h => (s / 2 + ζ) + R * bad n h) (δ := fun _ _ => δ)
    (stir := fun n h => √B * (Y + ζ) * √(1 / v) * √(told φ v η n h) + (√E * √B + E * B / (2 * s)) * told φ v η n h + R * bad n h)
    (s := fun n h a => √B * (Y + ζ) * √(1 / v) * √(nat φ v h a) + (√E * √B + E * B / (2 * s)) * nat φ v h a + R * bad n h)
    hη hN hT hC low high hκ hδ hu
    (fun n h hh g a => by
      by_cases hF : Belief.energy h.2.1.1 h.2.1.2 w ≤ E
      · obtain ⟨t1, t2⟩ := two hh hF
        have h1 := (abs_le.1 (t2 g a)).1
        have h2 := (abs_le.1 (hr' g a)).2
        rw [dotProduct_sub] at h1
        have := mul_nonneg hR0 (bad0 n h)
        change _ ≤ square φ E s D h.2.1 g a + _; unfold square; rw [t1]; linarith
      · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
        have : 0 ≤ E / (2 * s) * B := by positivity
        linarith [(abs_le.1 (true_le g a)).2, low _ h hh g a])
    (fun n h hh => by
      have h1 : ∀ a, I.hope h.2.1 h.1 a - W.r h.1 a ≤ (E * (v + B) / s * nat φ v h a + (s / 2 + ζ)) + R * bad n h := fun a => by
        have n0 := nat0 hh a
        have c1 : 0 ≤ E * (v + B) / s * nat φ v h a := by positivity
        have c3 := mul_nonneg hR0 (bad0 n h)
        by_cases hF : Belief.energy h.2.1.1 h.2.1.2 w ≤ E
        · obtain ⟨t1, t2⟩ := two hh hF
          have h1 := (abs_le.1 (t2 h.1 a)).2
          have h2 := (abs_le.1 (hr' h.1 a)).1
          rw [dotProduct_sub] at h1
          set q := φ h.1 a ⬝ᵥ h.2.1.1 *ᵥ φ h.1 a with hq
          have q0 : 0 ≤ q := (wide hh h.1 a).1
          have h3 : q ≤ (v + B) * nat φ v h a := by
            have h4 := nat_part hv q0
            rw [div_le_iff₀ (by linarith)] at h4
            have h5 := mul_le_mul_of_nonneg_left (wide hh h.1 a).2 n0
            change q ≤ (v + B) * Real.log (1 + q / v)
            change Real.log (1 + q / v) * q ≤ Real.log (1 + q / v) * B at h5
            linarith
          have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ E / s)
          have e1 : E / (2 * s) * q = E / s * q / 2 := by field_simp
          have e2 : E / s * ((v + B) * nat φ v h a) = E * (v + B) / s * nat φ v h a := by ring
          rw [e1] at h1; rw [e2] at h4
          change square φ E s D h.2.1 h.1 a - _ ≤ _; unfold square; rw [t1, ← hq, e1]; linarith
        · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
          have h5 : R = 2 * D * √B + E / (2 * s) * B := hR
          have h6 : 0 ≤ E / (2 * s) * B := by positivity
          linarith [(abs_le.1 (true_le h.1 a)).1, high _ h hh h.1 a]
      have h2 := sum_le_sum fun a (_ : a ∈ univ) => mul_le_mul_of_nonneg_left (h1 a) ((force_way η h.2.2).nn h.1 a)
      refine h2.trans (le_of_eq ?_)
      generalize E * (v + B) / s = c₁
      simp only [mul_add, sum_add_distrib, ← sum_mul, (force_way η h.2.2).one, one_mul, mul_left_comm _ c₁, ← mul_sum]
      rfl)
    (fun n h hh a o ho g a' => by
      by_cases hF : Belief.energy h.2.1.1 h.2.1.2 w ≤ E
      · have P := (pos _ _ hh).1
        have hy : |W.pay h.1 a o - φ h.1 a ⬝ᵥ w| ≤ Y + ζ := by
          rw [show W.pay h.1 a o - φ h.1 a ⬝ᵥ w = (W.pay h.1 a o - W.r h.1 a) + (W.r h.1 a - φ h.1 a ⬝ᵥ w) by ring]
          exact (abs_add_le _ _).trans (add_le_add (hc _ _ _ ho) (hr' _ _))
        have hh' := hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) ho)
        have h1 := mean_moves P hv hF hy (wide hh g a').2
        have h2 := mul_le_mul_of_nonneg_left (form_moves P hv (f := φ h.1 a) (wide hh g a').2) c0
        have t' : tame D (h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • Belief.gain v h.2.1.1 (φ h.1 a)) = h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • Belief.gain v h.2.1.1 (φ h.1 a) := by
          have p' := pos _ _ hh'
          refine ite_eq_left ?_
          rw [hD]
          refine near_true (P := Belief.stepP v (φ h.1 a) h.2.1.1) p'.1 p'.2 hS0 hS ?_
          have h3 := OneWorld.energy_step (φ := φ h.1 a) hv P h.2.1.2 w (W.pay h.1 a o) 0
          rw [add_zero] at h3
          rw [h3]
          have h4 : 0 ≤ (Belief.spread v h.2.1.1 (φ h.1 a))⁻¹ * (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) ^ 2 := mul_nonneg (inv_nonneg.2 (add_nonneg hv.le (wide hh _ _).1)) (sq_nonneg _)
          have h5 : v⁻¹ * (W.pay h.1 a o - φ h.1 a ⬝ᵥ w) ^ 2 ≤ (Y + ζ) ^ 2 / v := by
            rw [div_eq_inv_mul]; exact mul_le_mul_of_nonneg_left (sq_le_sq' (abs_le.1 hy).1 (abs_le.1 hy).2) (inv_nonneg.2 hv.le)
          linarith
        have e : √(nat φ v h a / v) = √(1 / v) * √(nat φ v h a) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
        have e2 : I.hope (I.write h.2.1 h.1 a (W.pay h.1 a o)) g a' - I.hope h.2.1 g a' = (φ g a' ⬝ᵥ (h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • Belief.gain v h.2.1.1 (φ h.1 a)) - φ g a' ⬝ᵥ h.2.1.2) + E / (2 * s) * (φ g a' ⬝ᵥ Belief.stepP v (φ h.1 a) h.2.1.1 *ᵥ φ g a' - φ g a' ⬝ᵥ h.2.1.1 *ᵥ φ g a') := by
          change square φ E s D (Belief.stepP v (φ h.1 a) h.2.1.1, h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • Belief.gain v h.2.1.1 (φ h.1 a)) g a' - square φ E s D h.2.1 g a' = _
          unfold square; rw [t', (two hh hF).1]; ring
        rw [e2]
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul (E / (2 * s)), abs_of_nonneg c0]
        change |_| ≤ _ * √(nat φ v h a / v) + _ * nat φ v h a at h1
        change _ ≤ E / (2 * s) * (B * nat φ v h a) at h2
        rw [e] at h1
        have e3 : E / (2 * s) * (B * nat φ v h a) = E * B / (2 * s) * nat φ v h a := by ring
        rw [e3] at h2
        have := mul_nonneg hR0 (bad0 n h); linarith
      · have := mul_le_mul_of_nonneg_left (bad1 n h hh hF) hR0
        have hh' := hh.next (a := ()) (o := (a, o)) trivial (mul_pos (soft_pos _ _) ho)
        have n0 := nat0 hh a
        have c1 : 0 ≤ √B * (Y + ζ) * √(1 / v) * √(nat φ v h a) := by positivity
        have c2 : 0 ≤ (√E * √B + E * B / (2 * s)) * nat φ v h a := by positivity
        have b1 := low _ h hh g a'; have b2 := high _ h hh g a'
        have b3 := low _ _ hh' g a'; have b4 := high _ _ hh' g a'
        rw [next_mem] at b3 b4
        rw [abs_le]; constructor <;> linarith)
    (fun n h hh => by
      have h3 := root_mean ((force_way η h.2.2).nn h.1) ((force_way η h.2.2).one h.1) (nat0 hh)
      have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ √B * (Y + ζ) * √(1 / v))
      generalize √B * (Y + ζ) * √(1 / v) = c₁ at h4 ⊢
      generalize (√E * √B + E * B / (2 * s)) = c₂
      simp only [mul_add, sum_add_distrib, ← sum_mul, (force_way η h.2.2).one, one_mul, mul_left_comm _ c₁, mul_left_comm _ c₂, ← mul_sum]
      simp only [told]; linarith) C σ (x₀ := x₀)
  refine hs0.trans ?_
  have e : (fun (n : ℕ) (h : FRec G A k) => (E * (v + B) / s * told φ v η n h + (s / 2 + ζ)) + R * bad n h + ((s / 2 + ζ) + R * bad n h) + 2 * T * (√B * (Y + ζ) * √(1 / v) * √(told φ v η n h) + (√E * √B + E * B / (2 * s)) * told φ v η n h + R * bad n h) + (sums L b σ N x₀ (under n h) / N + 2 * T * (min 2 (η * κ / 2) * δ))) =
      fun n h => ((E * (v + B) / s + 2 * T * (√E * √B + E * B / (2 * s))) * told φ v η n h + (2 * T * (√B * (Y + ζ) * √(1 / v))) * √(told φ v η n h)) + ((2 * R + 2 * T * R) * bad n h + (s + 2 * ζ + 2 * T * (min 2 (η * κ / 2) * δ))) + sums L b σ N x₀ (under n h) / N := by
    funext n h; ring
  rw [e, toll_add, toll_add, toll_add, toll_add, toll_mul (E * (v + B) / s + _), toll_mul (2 * T * _), toll_mul (2 * R + _), toll_const]
  have a1 := mul_le_mul_of_nonneg_left toldall (by positivity : 0 ≤ E * (v + B) / s + 2 * T * (√E * √B + E * B / (2 * s)))
  have a2 := mul_le_mul_of_nonneg_left rootall (by positivity : 0 ≤ 2 * T * (√B * (Y + ζ) * √(1 / v)))
  have a3 := mul_le_mul_of_nonneg_left badall (by positivity : 0 ≤ 2 * R + 2 * T * R)
  have e2 : √(1 / v) * √(N * J) = √(N * (J / v)) := by rw [← Real.sqrt_mul (by positivity)]; congr 1; ring
  rw [← e2]
  linarith
end Loss

/-! ### One vector for the table -/

section Store
variable {κ : Type*} [Fintype κ] {W : World Q O} {I : Mind G A M} {ψ : G → A → κ → ℝ} {voice : (G → A → ℝ) → M → κ → ℝ} {tell : Critic G A} {η : ℝ}

/-- The way of one vector: weights `exp (η ψ · Θ)`, at every place. -/
noncomputable def way (ψ : G → A → κ → ℝ) (η : ℝ) (Θ : κ → ℝ) : G → A → ℝ := force η fun g a => ψ g a ⬝ᵥ Θ

/-- **The agent.** A record is the place, the memory, and ONE vector. At every act the memory is written, and the vector is moved by what the critic says of the way in force. -/
noncomputable def moved (W : World Q O) (I : Mind G A M) (ψ : G → A → κ → ℝ) (voice : (G → A → ℝ) → M → κ → ℝ) (η : ℝ) : Life (G × M × (κ → ℝ)) Unit (A × O) :=
  drawn { p := fun h => W.p h.1, pay := fun h => W.pay h.1, next := fun h a o => (W.come h.1 a o, I.write h.2.1 h.1 a (W.pay h.1 a o), h.2.2 + voice (way ψ η h.2.2) h.2.1), nn := fun _ _ _ => W.nn _ _ _, one := fun _ _ => W.one _ _ }
    (fun h => way ψ η h.2.2 h.1) (fun _ _ => (soft_pos _ _).le) (fun _ => soft_one _)

/-- The table it stands for. -/
def table (ψ : G → A → κ → ℝ) (h : G × M × (κ → ℝ)) : Rec G A M := (h.1, h.2.1, fun g a => ψ g a ⬝ᵥ h.2.2)

lemma same_next (hT : ∀ π μ g a, ψ g a ⬝ᵥ voice π μ = tell π (I.hope μ) g a) (h : G × M × (κ → ℝ)) (y : A × O) : (life W I tell η).next (table ψ h) () y = table ψ ((moved W I ψ voice η).next h () y) := by
  change (_, _, _) = (_, _, _)
  congr 2
  funext g a
  change ψ g a ⬝ᵥ h.2.2 + tell _ _ g a = ψ g a ⬝ᵥ (h.2.2 + voice _ _)
  rw [dotProduct_add, hT]; rfl

lemma same_toll (hT : ∀ π μ g a, ψ g a ⬝ᵥ voice π μ = tell π (I.hope μ) g a) (e : ℕ → Rec G A M → ℝ) : ∀ n h, toll (moved W I ψ voice η) (fun _ _ => ()) (fun n h => e n (table ψ h)) n h = toll (life W I tell η) (fun _ _ => ()) e n (table ψ h)
  | 0, _ => rfl
  | n + 1, h => by
    change _ + ∑ y, _ = _ + ∑ y, _
    congr 1; refine sum_congr rfl fun y _ => ?_
    rw [same_next hT, ← same_toll hT e n]; rfl

lemma same_earn (hT : ∀ π μ g a, ψ g a ⬝ᵥ voice π μ = tell π (I.hope μ) g a) : ∀ n h, earn (moved W I ψ voice η) (fun _ _ => ()) n h = earn (life W I tell η) (fun _ _ => ()) n (table ψ h)
  | 0, _ => rfl
  | n + 1, h => by
    change ∑ y, _ = ∑ y, _
    refine sum_congr rfl fun y _ => ?_
    rw [same_next hT, ← same_earn hT n]; rfl

lemma same_met (hT : ∀ π μ g a, ψ g a ⬝ᵥ voice π μ = tell π (I.hope μ) g a) {N : ℕ} {x : G × M × (κ → ℝ)} {n h} (hh : Some (life W I tell η) N (table ψ x) n h) : ∃ h', Some (moved W I ψ voice η) N x n h' ∧ h = table ψ h' := by
  induction hh with
  | start => exact ⟨x, .start, rfl⟩
  | @next n h a o _ _ hp ih =>
    obtain ⟨h', i1, rfl⟩ := ih
    exact ⟨_, i1.next (a := a) (o := o) trivial hp, same_next hT h' o⟩
end Store

/-! ### Moves that keys carry -/

section Carry
variable {k j : Type*} [Fintype k] [DecidableEq k] [Fintype j] {φ : G → A → k → ℝ} {χ : G → A → j → ℝ} {Λ : (G → ℝ) → j → ℝ}

/-- **What is asked of the moves**: where an act leads is read, for any value `f` of places, by keys `χ` and one vector `Λ f`, up to a number at each place and `ε` times what `f` spreads by. What a place does whatever the act is free. -/
def Carries (Q : Map G A X) (χ : G → A → j → ℝ) (Λ : (G → ℝ) → j → ℝ) (ε : ℝ) : Prop := ∀ (f : G → ℝ) (r : ℝ), (∀ g g', f g - f g' ≤ r) → ∀ g, ∃ b, ∀ a, |χ g a ⬝ᵥ Λ f - ahead Q f g a - b| ≤ ε * r

/-- The keys of the vector: of the pay, their products, and of the moves. -/
def keys (φ : G → A → k → ℝ) (χ : G → A → j → ℝ) (g : G) (a : A) : k ⊕ (k × k) ⊕ j → ℝ := Sum.elim (φ g a) (Sum.elim (fun p => φ g a p.1 * φ g a p.2) (χ g a))

/-- What the vector is moved by: the mean, the doubt's matrix, and the lead of the way in force, read by the moves. -/
noncomputable def voice (Q : Map G A X) (z : G) (φ : G → A → k → ℝ) (Λ : (G → ℝ) → j → ℝ) (E s D : ℝ) (π : G → A → ℝ) (μ : Matrix k k ℝ × (k → ℝ)) : k ⊕ (k × k) ⊕ j → ℝ :=
  Sum.elim (tame D μ.2) (Sum.elim (fun p => E / (2 * s) * μ.1 p.1 p.2) (Λ (lead Q z π (square φ E s D μ))))

lemma voice_tells {z : G} {E s D : ℝ} (π : G → A → ℝ) (μ : Matrix k k ℝ × (k → ℝ)) (g : G) (a : A) : keys φ χ g a ⬝ᵥ voice Q z φ Λ E s D π μ = square φ E s D μ g a + χ g a ⬝ᵥ Λ (lead Q z π (square φ E s D μ)) := by
  rw [keys, voice, sumElim_dotProduct_sumElim, sumElim_dotProduct_sumElim, square, ← add_assoc]
  congr 2
  simp only [dotProduct, mulVec, Fintype.sum_prod_type, mul_sum]
  exact sum_congr rfl fun i _ => sum_congr rfl fun i' _ => by ring

variable {W : World Q O} {w : k → ℝ} {v ζ Y S B E s D R η T ε : ℝ} {N : ℕ} {g₀ z : G}

/-- What a mistake `e` of the vector tells too little of an act, beside the way. -/
def astray {κ : Type*} [Fintype κ] (ψ : G → A → κ → ℝ) (π : G → A → ℝ) (e : κ → ℝ) (g : G) (a : A) : ℝ := ∑ a', π g a' * (ψ g a' ⬝ᵥ e) - ψ g a ⬝ᵥ e

/-- **One vector for all places, and a critic that errs.** What the vector is moved by is off by `err`, any vector, of the way and the hope. Then its mistake counts in two ways: `astray`, along the keys of the OTHER's life, with its sign; and `ρ`, anywhere, which by a small step is made small. -/
theorem erring [Nonempty k] {err : (G → A → ℝ) → (G → A → ℝ) → k ⊕ (k × k) ⊕ j → ℝ} {ρ κ : ℝ} (hη : 0 < η) (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hs : 0 < s) (hS0 : 0 ≤ S) (hT : 0 ≤ T) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hD : D = S + √(E + (Y + ζ) ^ 2 / v)) (hR : R = 2 * D * √B + E / (2 * s) * B) (hQ : Carries Q χ Λ ε) (hκ : κ = R * (1 + T) + 2 * (ε * (R * T) + ρ))
    (hC : ∀ n h, Some (moved W (written φ v (square φ E s D)) (keys φ χ) (fun π μ => voice Q z φ Λ E s D π μ + err π (square φ E s D μ)) η) N (g₀, (1, 0), 0) n h → Comes Q (way (keys φ χ) η h.2.2) z T)
    (hρ : ∀ n h, Some (moved W (written φ v (square φ E s D)) (keys φ χ) (fun π μ => voice Q z φ Λ E s D π μ + err π (square φ E s D μ)) η) N (g₀, (1, 0), 0) (n + 1) h → ∀ g, ∃ b, ∀ a, |keys φ χ g a ⬝ᵥ err (way (keys φ χ) η h.2.2) (square φ E s D h.2.1) - b| ≤ ρ)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (moved W (written φ v (square φ E s D)) (keys φ χ) (fun π μ => voice Q z φ Λ E s D π μ + err π (square φ E s D μ)) η) (fun _ _ => ()) N (g₀, (1, 0), 0) ≤
      (E * (v + B) / s * nats k B v N + N * s + 2 * N * ζ) + 2 * T * (√B * (Y + ζ) * √(N * (nats k B v N / v)) + (√E * √B + E * B / (2 * s)) * nats k B v N)
      + toll (moved W (written φ v (square φ E s D)) (keys φ χ) (fun π μ => voice Q z φ Λ E s D π μ + err π (square φ E s D μ)) η) (fun _ _ => ()) (fun _ h => sums L b σ N x₀ (astray (keys φ χ) (way (keys φ χ) η h.2.2) (err (way (keys φ χ) η h.2.2) (square φ E s D h.2.1))) / N) N (g₀, (1, 0), 0)
      + 2 * T * (N * (min 2 (η * κ / 2) * (ε * (R * T) + ρ))) + 2 * (N * (ε * (R * T))) + Real.log (Fintype.card A) / η + (9 * (R * T) + 2 * R) := by
  set I := written φ v (square φ E s D) with hI
  set vo := fun (π : G → A → ℝ) (μ : Matrix k k ℝ × (k → ℝ)) => voice Q z φ Λ E s D π μ + err π (square φ E s D μ) with hvo
  set tell : Critic G A := fun π u g a => u g a + χ g a ⬝ᵥ Λ (lead Q z π u) + keys φ χ g a ⬝ᵥ err π u with htell
  have hV : ∀ π μ g a, keys φ χ g a ⬝ᵥ vo π μ = tell π (I.hope μ) g a := fun π μ g a => by
    simp only [hvo]; rw [dotProduct_add, voice_tells]; rfl
  have e0 : table (keys φ χ) (g₀, ((1 : Matrix k k ℝ), (0 : k → ℝ)), 0) = (g₀, (1, 0), 0) := by
    change (_, _, _) = (_, _, _); congr 2; funext g a; exact dotProduct_zero _
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hE0 : 0 ≤ E := by rw [hE, reach]; positivity
  have hD0 : 0 ≤ D := by rw [hD]; positivity
  have hR0 : 0 ≤ R := by rw [hR]; positivity
  have c0 : 0 ≤ E / (2 * s) := by positivity
  have hC' : ∀ n h, Some (life W I tell η) N (g₀, (1, 0), 0) n h → Comes Q (force η h.2.2) z T := fun n h hh => by
    rw [← e0] at hh; obtain ⟨h', i1, rfl⟩ := same_met hV hh; exact hC n h' i1
  have hρ' : ∀ n h, Some (life W I tell η) N (g₀, (1, 0), 0) (n + 1) h → ∀ g, ∃ b, ∀ a, |keys φ χ g a ⬝ᵥ err (force η h.2.2) (square φ E s D h.2.1) - b| ≤ ρ := fun n h hh => by
    rw [← e0] at hh; obtain ⟨h', i1, rfl⟩ := same_met hV hh; exact hρ n h' i1
  obtain ⟨pos, -⟩ := own_life (g₀ := g₀) (tell := tell) (η := η) (hope := square φ E s D) hN hv hY hr' hc hS hB hE
  have low : ∀ n h, Some (life W I tell η) N (g₀, (1, 0), 0) n h → ∀ g a, -(D * √B) ≤ square φ E s D h.2.1 g a := fun n h hh g a => by
    have h1 := (abs_le.1 (tame_le (m := h.2.1.2) (hB g a) hD0)).1
    have h2 := mul_nonneg c0 (Gaussian.form_nonneg (pos _ _ hh).1 (φ g a))
    unfold square; linarith
  have high : ∀ n h, Some (life W I tell η) N (g₀, (1, 0), 0) n h → ∀ g a, square φ E s D h.2.1 g a ≤ -(D * √B) + R := fun n h hh g a => by
    have h1 := (abs_le.1 (tame_le (m := h.2.1.2) (hB g a) hD0)).2
    have h2 := mul_le_mul_of_nonneg_left (((pos _ _ hh).2 (φ g a)).trans (hB g a)) c0
    unfold square; rw [hR]; linarith
  have split : ∀ (π u : G → A → ℝ) g a, tell π u g a = worth Q z π u g a + (χ g a ⬝ᵥ Λ (lead Q z π u) - ahead Q (lead Q z π u) g a) + keys φ χ g a ⬝ᵥ err π u := fun π u g a => by
    simp only [htell, worth]; ring
  have move : ∀ n h, Some (life W I tell η) N (g₀, (1, 0), 0) (n + 1) h → ∀ g, ∃ b, ∀ a, |χ g a ⬝ᵥ Λ (lead Q z (force η h.2.2) (square φ E s D h.2.1)) - ahead Q (lead Q z (force η h.2.2) (square φ E s D h.2.1)) g a - b| ≤ ε * (R * T) := fun n h hh g => by
    obtain ⟨-, -, -, sp⟩ := lead_spec (g₀ := z) (force_way η h.2.2) ((hC' _ _ hh).settles (force_way η h.2.2)) (low _ _ hh) (high _ _ hh)
    exact hQ _ _ sp g
  have off : ∀ n h, Some (life W I tell η) N (g₀, (1, 0), 0) (n + 1) h → ∀ g, ∃ b, ∀ a, |tell (force η h.2.2) (square φ E s D h.2.1) g a - worth Q z (force η h.2.2) (square φ E s D h.2.1) g a - b| ≤ ε * (R * T) + ρ := fun n h hh g => by
    obtain ⟨b₁, h1⟩ := move n h hh g
    obtain ⟨b₂, h2⟩ := hρ' n h hh g
    refine ⟨b₁ + b₂, fun a => ?_⟩
    rw [split]
    refine (le_of_eq ?_).trans ((abs_add_le _ _).trans (add_le_add (h1 a) (h2 a)))
    congr 1; ring
  have h := squared (z := z) (T := T) (tell := tell) (δ := ε * (R * T) + ρ) (κ := κ) (under := fun _ h g a => 2 * (ε * (R * T)) + astray (keys φ χ) (force η h.2.2) (err (force η h.2.2) (square φ E s D h.2.1)) g a) hη hN hv hY hs hS0 hT hr' hc hS hB hE hD hR hC' off
    (fun n h hh g a a' => by
      obtain ⟨b, hb⟩ := off n h hh g
      have h1 := worth_spread (g₀ := z) (force_way η h.2.2) ((hC' _ _ hh).settles (force_way η h.2.2)) (low _ _ hh) (high _ _ hh) g a a'
      rw [hκ]; linarith [(abs_le.1 (hb a)).2, (abs_le.1 (hb a')).1])
    (fun n h hh g a => by
      obtain ⟨b, hb⟩ := move n h hh g
      have hw := force_way η h.2.2
      set π := force η h.2.2
      set u := square φ E s D h.2.1
      have m1 : ∑ a, π g a * (χ g a ⬝ᵥ Λ (lead Q z π u) - ahead Q (lead Q z π u) g a) ≤ b + ε * (R * T) := by
        rw [← one_mul (b + _), ← hw.one g, sum_mul]
        exact sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (by linarith [(abs_le.1 (hb a)).2]) (hw.nn g a)
      have m2 := (abs_le.1 (hb a)).1
      have m3 : ∑ a, π g a * tell π u g a = ∑ a, π g a * worth Q z π u g a + ∑ a, π g a * (χ g a ⬝ᵥ Λ (lead Q z π u) - ahead Q (lead Q z π u) g a) + ∑ a, π g a * (keys φ χ g a ⬝ᵥ err π u) := by
        simp only [split, mul_add, sum_add_distrib]
      rw [m3, split, astray]; linarith) C σ (g₀ := g₀) (x₀ := x₀)
  have e1 : (fun (_ : ℕ) (h : FRec G A k) => sums L b σ N x₀ (fun g a => 2 * (ε * (R * T)) + astray (keys φ χ) (force η h.2.2) (err (force η h.2.2) (square φ E s D h.2.1)) g a) / N) =
      fun _ h => 2 * (ε * (R * T)) + sums L b σ N x₀ (astray (keys φ χ) (force η h.2.2) (err (force η h.2.2) (square φ E s D h.2.1))) / N := by
    funext _ h; rw [sums_add (fun _ _ => 2 * (ε * (R * T))), sums_const, add_div, mul_div_cancel_left₀ _ hN'.ne']
  rw [e1, toll_add, toll_const] at h
  set ex : ℕ → FRec G A k → ℝ := fun _ h => sums L b σ N x₀ (astray (keys φ χ) (force η h.2.2) (err (force η h.2.2) (square φ E s D h.2.1))) / N with hex
  have e2 := same_toll (κ := k ⊕ (k × k) ⊕ j) (W := W) (I := I) (ψ := keys φ χ) (voice := vo) (tell := tell) (η := η) hV ex N (g₀, (1, 0), 0)
  rw [e0] at e2
  rw [same_earn hV, e0]
  have e3 : (fun (_ : ℕ) (h : G × (Matrix k k ℝ × (k → ℝ)) × (k ⊕ (k × k) ⊕ j → ℝ)) => sums L b σ N x₀ (astray (keys φ χ) (way (keys φ χ) η h.2.2) (err (way (keys φ χ) η h.2.2) (square φ E s D h.2.1))) / N) = fun n h => ex n (table (keys φ χ) h) := rfl
  rw [e3, e2]
  linarith

/-- **One vector for all places.** `d` numbers for the mean, `d²` for what is known, and `d + d² + |j|` for the acts at all places, met or not. Against any agent, on any record, told the world. -/
theorem one_vector [Nonempty k] (hη : 0 < η) (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hs : 0 < s) (hS0 : 0 ≤ S) (hT : 0 ≤ T) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hD : D = S + √(E + (Y + ζ) ^ 2 / v)) (hR : R = 2 * D * √B + E / (2 * s) * B) (hQ : Carries Q χ Λ ε)
    (hC : ∀ n h, Some (moved W (written φ v (square φ E s D)) (keys φ χ) (voice Q z φ Λ E s D) η) N (g₀, (1, 0), 0) n h → Comes Q (way (keys φ χ) η h.2.2) z T)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (moved W (written φ v (square φ E s D)) (keys φ χ) (voice Q z φ Λ E s D) η) (fun _ _ => ()) N (g₀, (1, 0), 0) ≤
      (E * (v + B) / s * nats k B v N + N * s + 2 * N * ζ) + 2 * T * (√B * (Y + ζ) * √(N * (nats k B v N / v)) + (√E * √B + E * B / (2 * s)) * nats k B v N)
      + 2 * (1 + T * min 2 (η * (R * (1 + T + 2 * ε * T)) / 2)) * (N * (ε * (R * T))) + Real.log (Fintype.card A) / η + (9 * (R * T) + 2 * R) := by
  have e : (fun (π : G → A → ℝ) (μ : Matrix k k ℝ × (k → ℝ)) => voice Q z φ Λ E s D π μ + (fun (_ _ : G → A → ℝ) => (0 : k ⊕ (k × k) ⊕ j → ℝ)) π (square φ E s D μ)) = voice Q z φ Λ E s D := by
    funext π μ; exact add_zero _
  have h := erring (z := z) (T := T) (χ := χ) (Λ := Λ) (err := fun _ _ => 0) (ρ := 0) (κ := R * (1 + T + 2 * ε * T)) hη hN hv hY hs hS0 hT hr' hc hS hB hE hD hR hQ (by ring) (by rw [e]; exact hC) (fun n h _ g => ⟨0, fun a => by simp⟩) C σ (g₀ := g₀) (x₀ := x₀)
  have e1 : ∀ π : G → A → ℝ, sums L b σ N x₀ (astray (keys φ χ) π 0) / N = 0 := fun π => by
    have : astray (keys φ χ) π 0 = fun _ _ => 0 := by funext g a; simp [astray]
    rw [this, sums_const, mul_zero, zero_div]
  simp only [e1] at h
  rw [e, toll_const] at h
  refine h.trans (le_of_eq (by ring))
end Carry

/-! ### A ride with stops: places without number -/

section Ride
variable {k j : Type*} [Fintype k] [DecidableEq k] [Fintype j] {φ : G → A → k → ℝ} {χ : G → A → j → ℝ} {τ : G → G} {y : j → G} {q p : ℝ}

/-- `G` is any set of places, say the circle, and `τ` a drift on it, say a turn by an angle. An act rides on with `τ` by the chance `1 - q`; by `q` it stops, and WHERE is up to the place and the act: at `y i` by the chance `χ g a i`. -/
def ride (τ : G → G) (y : j → G) (χ : G → A → j → ℝ) (q : ℝ) (hq : q ≤ 1) (hχ : ∀ g a i, 0 ≤ χ g a i) (h1 : ∀ g a, ∑ i, χ g a i = q) : Map G A (Option j) where
  c g a := fun x => x.elim (1 - q) (χ g a)
  go g _ := fun x => x.elim (τ g) y
  nn g a x := by cases x; exacts [sub_nonneg.2 hq, hχ _ _ _]
  one g a := by rw [Fintype.sum_option]; simp only [Option.elim, h1]; ring

variable {hq : q ≤ 1} {hχ : ∀ g a i, 0 ≤ χ g a i} {h1 : ∀ g a, ∑ i, χ g a i = q}

lemma ride_ahead (f : G → ℝ) (g : G) (a : A) : ahead (ride τ y χ q hq hχ h1) f g a = (1 - q) * f (τ g) + χ g a ⬝ᵥ (f ∘ y) := by
  simp only [ahead, ride]; rw [Fintype.sum_option]; rfl

/-- The stops carry it, exactly, for every value of places. -/
lemma ride_carries : Carries (ride τ y χ q hq hχ h1) χ (fun f => f ∘ y) 0 := fun f r _ g => ⟨-((1 - q) * f (τ g)), fun a => by rw [ride_ahead]; simp⟩

/-- And every way comes to a stop that every act may lead to. -/
lemma ride_comes {i₀ : j} (hp : 0 < p) (hi : ∀ g a, p ≤ χ g a i₀) {π : G → A → ℝ} (hπ : IsWay π) : Comes (ride τ y χ q hq hχ h1) π (y i₀) (1 / p) := by
  classical
  have p0 : 0 ≤ 1 / p := by positivity
  refine ⟨fun _ => 1 / p, fun _ => ⟨p0, le_rfl⟩, fun g => ?_⟩
  have o1 : ∀ g, SlowActs.off (y i₀) (fun _ => 1 / p) g ≤ 1 / p := fun g => by unfold SlowActs.off; split_ifs; exacts [p0, le_rfl]
  have h2 : ∀ a, ahead (ride τ y χ q hq hχ h1) (SlowActs.off (y i₀) fun _ => 1 / p) g a ≤ 1 / p - 1 := fun a => by
    rw [ride_ahead]
    have h3 : χ g a ⬝ᵥ (SlowActs.off (y i₀) (fun _ => 1 / p) ∘ y) ≤ (q - χ g a i₀) * (1 / p) := by
      rw [← h1 g a, dotProduct, ← add_sum_erase _ _ (mem_univ i₀), ← add_sum_erase _ (χ g a) (mem_univ i₀), add_sub_cancel_left, sum_mul]
      have : SlowActs.off (y i₀) (fun _ => 1 / p) (y i₀) = 0 := by simp [SlowActs.off]
      rw [Function.comp_apply, this, mul_zero, zero_add]
      exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (o1 _) (hχ _ _ _)
    have h4 := mul_le_mul_of_nonneg_left (o1 (τ g)) (sub_nonneg.2 hq)
    have h5 := mul_le_mul_of_nonneg_right (hi g a) p0
    rw [mul_one_div_cancel hp.ne'] at h5
    linarith
  have h3 := sum_le_sum fun a (_ : a ∈ univ) => mul_le_mul_of_nonneg_left (h2 a) (hπ.nn g a)
  rw [← sum_mul, hπ.one, one_mul] at h3
  change 1 + ∑ a, _ ≤ _; linarith

variable {W : World (ride τ y χ q hq hχ h1) O} {w : k → ℝ} {v ζ Y S B E s D R η : ℝ} {N : ℕ} {g₀ : G}

/-- **On a ride nothing is left to ask**: no way need be shown to come home, whatever the places, and the vector has `d + d² + |j|` numbers. -/
theorem on_a_ride [Nonempty k] {i₀ : j} (hp : 0 < p) (hi : ∀ g a, p ≤ χ g a i₀) (hη : 0 < η) (hN : 0 < N) (hv : 0 < v) (hY : 0 < Y) (hs : 0 < s) (hS0 : 0 ≤ S) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hD : D = S + √(E + (Y + ζ) ^ 2 / v)) (hR : R = 2 * D * √B + E / (2 * s) * B)
    {H : Type*} {L : Life H A O} {b : H → G} (C : Over W L b) (σ : ℕ → H → A) {x₀ : H} :
    earn L σ N x₀ - earn (moved W (written φ v (square φ E s D)) (keys φ χ) (voice (ride τ y χ q hq hχ h1) (y i₀) φ (fun f => f ∘ y) E s D) η) (fun _ _ => ()) N (g₀, (1, 0), 0) ≤
      (E * (v + B) / s * nats k B v N + N * s + 2 * N * ζ) + 2 / p * (√B * (Y + ζ) * √(N * (nats k B v N / v)) + (√E * √B + E * B / (2 * s)) * nats k B v N)
      + Real.log (Fintype.card A) / η + (9 * R / p + 2 * R) := by
  have h := one_vector (z := y i₀) (T := 1 / p) (ε := 0) hη hN hv hY hs hS0 (by positivity) hr' hc hS hB hE hD hR ride_carries (fun _ _ _ => ride_comes hp hi (force_way _ _)) C σ (g₀ := g₀) (x₀ := x₀)
  refine h.trans (le_of_eq (by ring))

/-- On the circle a turn by no part of the whole never meets a place twice. -/
lemma never_twice {α : AddCircle (1 : ℝ)} (h : ¬IsOfFinAddOrder α) (x : AddCircle (1 : ℝ)) : Function.Injective fun n : ℕ => x + n • α := fun _ _ e => injective_nsmul_iff_not_isOfFinAddOrder.2 h (add_left_cancel e)
end Ride

/-! ### A critic right at own keys -/

section Own
variable {κ ι : Type*} [Fintype κ] [Fintype ι]

/-- **As right elsewhere as the key is near a mix of own ones.** `e` is what the vector has wrong; it is within `ε i` at own keys `x i`. -/
theorem near_own {x : ι → κ → ℝ} {e : κ → ℝ} {ε : ι → ℝ} (h : ∀ i, |x i ⬝ᵥ e| ≤ ε i) (c : ι → ℝ) (u : κ → ℝ) : |u ⬝ᵥ e| ≤ ∑ i, |c i| * ε i + √((u - ∑ i, c i • x i) ⬝ᵥ (u - ∑ i, c i • x i)) * √(e ⬝ᵥ e) := by
  classical
  set r := u - ∑ i, c i • x i with hr
  have h1 : u ⬝ᵥ e = ∑ i, c i * (x i ⬝ᵥ e) + r ⬝ᵥ e := by
    rw [hr, sub_dotProduct, sum_dotProduct]; simp only [smul_dotProduct, smul_eq_mul]; ring
  have h2 : |r ⬝ᵥ e| ≤ √(r ⬝ᵥ r) * √(e ⬝ᵥ e) := by
    have := dot_le (x := e) (m := r) (B := e ⬝ᵥ e) (D := √(r ⬝ᵥ r)) le_rfl (Real.sqrt_nonneg _) (Real.sq_sqrt (dot_nonneg r)).ge
    rwa [dotProduct_comm] at this
  rw [h1]
  refine (abs_add_le _ _).trans (add_le_add ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)) h2)
  rw [abs_mul]; exact mul_le_mul_of_nonneg_left (h i) (abs_nonneg _)

/-- So of a mistake only what lies along `Σ π ψ - ψ(g,a)`, the way's mean key less the key of the other's act, is ever paid by `astray`: with this vector for `u`, `near_own` prices it. -/
theorem astray_near {ψ : G → A → κ → ℝ} {π : G → A → ℝ} {g : G} {a : A} {x : ι → κ → ℝ} {e : κ → ℝ} {ε : ι → ℝ} (h : ∀ i, |x i ⬝ᵥ e| ≤ ε i) (c : ι → ℝ) {u : κ → ℝ} (hu : u = ∑ a', π g a' • ψ g a' - ψ g a) :
    astray ψ π e g a ≤ ∑ i, |c i| * ε i + √((u - ∑ i, c i • x i) ⬝ᵥ (u - ∑ i, c i • x i)) * √(e ⬝ᵥ e) := by
  refine (le_of_eq ?_).trans ((le_abs_self _).trans (near_own h c u))
  rw [hu, sub_dotProduct, sum_dotProduct, astray]; simp only [smul_dotProduct, smul_eq_mul]

/-- **And no more is known.** What of the key lies across all own ones is hidden: there is a mistake of any size `t` that no own key shows and that is `t` times that length there. -/
theorem hidden {x : ι → κ → ℝ} {r : κ → ℝ} (hr : ∀ i, x i ⬝ᵥ r = 0) (h0 : 0 < r ⬝ᵥ r) (c : ι → ℝ) {t : ℝ} (ht : 0 ≤ t) : ∃ e : κ → ℝ, √(e ⬝ᵥ e) = t ∧ (∀ i, x i ⬝ᵥ e = 0) ∧ (r + ∑ i, c i • x i) ⬝ᵥ e = t * √(r ⬝ᵥ r) := by
  have l0 : 0 < √(r ⬝ᵥ r) := Real.sqrt_pos.2 h0
  have l1 : √(r ⬝ᵥ r) * √(r ⬝ᵥ r) = r ⬝ᵥ r := Real.mul_self_sqrt h0.le
  refine ⟨(t / √(r ⬝ᵥ r)) • r, ?_, fun i => by rw [dotProduct_smul, hr, smul_zero], ?_⟩
  · have e : t / √(r ⬝ᵥ r) * (t / √(r ⬝ᵥ r) * (r ⬝ᵥ r)) = t ^ 2 := by
      calc _ = t / √(r ⬝ᵥ r) * (t / √(r ⬝ᵥ r) * (√(r ⬝ᵥ r) * √(r ⬝ᵥ r))) := by rw [l1]
        _ = _ := by field_simp
    rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, e]
    exact Real.sqrt_sq ht
  · have : (∑ i, c i • x i) ⬝ᵥ r = 0 := by rw [sum_dotProduct]; exact sum_eq_zero fun i _ => by rw [smul_dotProduct, hr, smul_zero]
    rw [dotProduct_smul, add_dotProduct, this, add_zero, smul_eq_mul]; nth_rw 2 [← l1]; field_simp

/-- A key for each act at each place. -/
def each (g a : Bool) : Bool × Bool → ℝ := Pi.single (g, a) 1
/-- What `SlowActs.blind` says, as a vector: right on the keys the agent meets, and naught, as at birth, on those of the far place. -/
noncomputable def said (π : Bool → Bool → ℝ) (_ : Unit) (p : Bool × Bool) : ℝ := blind π fare p.1 p.2

/-- **`SlowActs.unmet` with one vector.** The far keys are across the own ones, met `1 + 4 / η` times at most; the loss is `N / 4 - 1`. -/
theorem unmet_vector {η : ℝ} (hη : 0 < η) (N : ℕ) :
    toll (moved town sure each said η) (fun _ _ => ()) (fun _ h => if h.1 then 1 else 0) N (false, (), 0) ≤ 1 + 4 / η ∧ (N : ℝ) / 4 - 1 ≤ earn walk (fun _ _ => true) N false - earn (moved town sure each said η) (fun _ _ => ()) N (false, (), 0) := by
  have hV : ∀ π μ g a, each g a ⬝ᵥ said π μ = blind π (sure.hope μ) g a := fun π μ g a => by rw [each, single_dotProduct, one_mul]; rfl
  have e0 : table each (false, (), 0) = ((false, (), 0) : Rec Bool Bool Unit) := by
    change (_, _, _) = (_, _, _); congr 2; funext g a; exact dotProduct_zero _
  have h := unmet hη N
  rw [← e0, ← same_earn hV, ← same_toll hV] at h
  exact h
end Own
end OneVector
end Bamdp

#print axioms Bamdp.OneVector.rises
#print axioms Bamdp.OneVector.rise
#print axioms Bamdp.OneVector.squared
#print axioms Bamdp.OneVector.erring
#print axioms Bamdp.OneVector.one_vector
#print axioms Bamdp.OneVector.on_a_ride
#print axioms Bamdp.OneVector.never_twice
#print axioms Bamdp.OneVector.near_own
#print axioms Bamdp.OneVector.astray_near
#print axioms Bamdp.OneVector.hidden
#print axioms Bamdp.OneVector.unmet_vector
